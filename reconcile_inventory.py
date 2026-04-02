"""
Inventory Reconciliation Pipeline
====================================

Compares physical warehouse counts against system-of-record values
to identify discrepancies. Produces a reconciliation report as a
Delta table consumed by the supply chain analytics dashboard.
"""

import os
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def load_warehouse_counts(spark, config: dict) -> DataFrame:
    """Load physical inventory counts from the warehouse scanning system.

    Reads the latest batch of barcode-scanned counts uploaded by
    warehouse staff at the end of each shift.

    Args:
        spark: Active SparkSession (provided by caller).
        config: Pipeline configuration with 'warehouse_counts_path'.

    Returns:
        DataFrame with sku, warehouse_id, physical_count, scan_date.
    """
    # Read from the configured path (not hardcoded)
    source_path = config["warehouse_counts_path"]
    return spark.read.format("delta").load(source_path)


def load_system_inventory(spark, config: dict) -> DataFrame:
    """Load expected inventory levels from the ERP system.

    The ERP export runs nightly and contains the system-of-record
    quantities for each SKU across all warehouses.

    Args:
        spark: Active SparkSession.
        config: Pipeline configuration with 'erp_inventory_path'.

    Returns:
        DataFrame with sku, warehouse_id, expected_count, export_date.
    """
    source_path = config["erp_inventory_path"]
    return spark.read.format("delta").load(source_path)


def reconcile_inventory(physical: DataFrame,
                        system: DataFrame) -> DataFrame:
    """Compare physical counts to system records and flag discrepancies.

    Joins the two datasets on SKU and warehouse, calculates the
    variance, and classifies each item as matched, over, or under.

    Args:
        physical: DataFrame of physical warehouse counts.
        system: DataFrame of ERP system inventory levels.

    Returns:
        Reconciliation DataFrame with variance analysis.
    """
    # Join physical counts with system-of-record
    joined = physical.join(
        system,
        on=["sku", "warehouse_id"],
        how="full_outer"
    )

    # Calculate variance between physical and expected
    reconciled = joined.withColumn(
        "variance",
        F.coalesce(F.col("physical_count"), F.lit(0))
        - F.coalesce(F.col("expected_count"), F.lit(0))
    )

    # Classify the discrepancy type
    reconciled = reconciled.withColumn(
        "status",
        F.when(F.col("variance") == 0, "matched")
        .when(F.col("variance") > 0, "overage")
        .when(F.col("variance") < 0, "shortage")
        .otherwise("unknown")
    )

    # Add a severity flag for significant discrepancies
    reconciled = reconciled.withColumn(
        "severity",
        F.when(
            F.abs(F.col("variance")) > 100, "critical"
        ).when(
            F.abs(F.col("variance")) > 10, "warning"
        ).otherwise("normal")
    )

    return reconciled


def compute_summary_metrics(reconciled: DataFrame) -> DataFrame:
    """Aggregate reconciliation results by warehouse for the dashboard.

    Produces warehouse-level summary statistics including total
    discrepancies, variance value, and accuracy percentage.

    Args:
        reconciled: Full reconciliation DataFrame.

    Returns:
        Summary metrics grouped by warehouse.
    """
    # Group by warehouse and compute summary stats
    summary = reconciled.groupBy("warehouse_id").agg(
        F.count("*").alias("total_skus"),
        F.sum(
            F.when(F.col("status") == "matched", 1).otherwise(0)
        ).alias("matched_count"),
        F.sum(
            F.when(F.col("status") != "matched", 1).otherwise(0)
        ).alias("discrepancy_count"),
        F.sum(F.abs(F.col("variance"))).alias("total_variance_units"),
        F.sum(
            F.when(F.col("severity") == "critical", 1).otherwise(0)
        ).alias("critical_items"),
    )

    # Calculate accuracy percentage
    summary = summary.withColumn(
        "accuracy_pct",
        F.round(F.col("matched_count") / F.col("total_skus") * 100, 2)
    )

    return summary


def write_reconciliation_report(reconciled: DataFrame,
                                summary: DataFrame,
                                config: dict) -> None:
    """Persist reconciliation results to Delta tables.

    Writes both the detailed line-level reconciliation and the
    warehouse-level summary for downstream consumption.

    Args:
        reconciled: Detailed reconciliation DataFrame.
        summary: Warehouse-level summary DataFrame.
        config: Pipeline configuration with output paths.
    """
    # Write detailed results as Delta
    detail_path = config["reconciliation_detail_path"]
    reconciled.write.format("delta").mode("overwrite").save(detail_path)

    # Write summary as Delta
    summary_path = config["reconciliation_summary_path"]
    summary.write.format("delta").mode("overwrite").save(summary_path)

    # Log completion metrics
    total = reconciled.count()
    discrepancies = reconciled.filter(F.col("status") != "matched").count()
    print(f"✅ Reconciliation complete: {total} SKUs, {discrepancies} discrepancies")


def run_reconciliation(spark, config: dict) -> None:
    """Execute the full inventory reconciliation pipeline.

    Orchestrates data loading, comparison, metrics computation,
    and result persistence.

    Args:
        spark: Active SparkSession.
        config: Full pipeline configuration dictionary.
    """
    # Step 1: Load source data
    physical = load_warehouse_counts(spark, config)
    system = load_system_inventory(spark, config)

    # Step 2: Reconcile physical vs system
    reconciled = reconcile_inventory(physical, system)

    # Step 3: Compute warehouse-level summaries
    summary = compute_summary_metrics(reconciled)

    # Step 4: Persist results
    write_reconciliation_report(reconciled, summary, config)
