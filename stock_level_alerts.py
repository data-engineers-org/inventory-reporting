"""
Stock Level Alert Monitor
===========================

Monitors inventory levels and flags items approaching reorder points.
Generates alerts for the procurement team when stock runs low.
"""

import os
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def identify_low_stock_items(spark, config: dict) -> DataFrame:
    """Find items where current stock is below the reorder threshold.

    Compares current inventory levels against configured reorder
    points to proactively trigger procurement orders.

    Args:
        spark: Active SparkSession.
        config: Dictionary with 'current_stock_path' and 'reorder_config_path'.

    Returns:
        DataFrame of items needing reorder, with urgency classification.
    """
    # Load current stock levels from the configured source
    stock_path = config["current_stock_path"]
    current_stock = spark.read.format("delta").load(stock_path)

    # Load reorder point configuration
    reorder_path = config["reorder_config_path"]
    reorder_config = spark.read.format("delta").load(reorder_path)

    # Join stock with reorder thresholds
    joined = current_stock.join(reorder_config, on="sku", how="inner")

    # Calculate stock ratio relative to reorder point
    low_stock = joined.withColumn(
        "stock_ratio",
        F.col("current_quantity") / F.col("reorder_point")
    )

    # Classify urgency based on how close to reorder point
    low_stock = low_stock.withColumn(
        "urgency",
        F.when(F.col("stock_ratio") <= 0.25, "critical")
        .when(F.col("stock_ratio") <= 0.50, "high")
        .when(F.col("stock_ratio") <= 0.75, "medium")
        .when(F.col("stock_ratio") <= 1.00, "low")
        .otherwise("adequate")
    )

    # Filter to items that need attention
    needs_attention = low_stock.filter(F.col("urgency") != "adequate")

    return needs_attention


def generate_reorder_recommendations(low_stock: DataFrame) -> DataFrame:
    """Compute recommended reorder quantities based on stock levels.

    Uses the difference between optimal stock level and current
    quantity to suggest order amounts, rounded up to the nearest
    case pack size.

    Args:
        low_stock: DataFrame of items below reorder threshold.

    Returns:
        DataFrame with reorder quantity recommendations.
    """
    # Calculate raw reorder quantity needed
    recommendations = low_stock.withColumn(
        "raw_reorder_qty",
        F.col("optimal_stock_level") - F.col("current_quantity")
    )

    # Round up to nearest case pack for ordering efficiency
    recommendations = recommendations.withColumn(
        "recommended_order_qty",
        F.ceil(F.col("raw_reorder_qty") / F.col("case_pack_size"))
        * F.col("case_pack_size")
    )

    # Estimate order cost based on unit cost and quantity
    recommendations = recommendations.withColumn(
        "estimated_cost",
        F.col("recommended_order_qty") * F.col("unit_cost")
    )

    return recommendations


def write_alerts(alerts: DataFrame, config: dict) -> None:
    """Write stock alert data to the Delta table for dashboard consumption.

    Appends new alerts with a timestamp so the procurement team
    can track alert history and response times.

    Args:
        alerts: DataFrame with reorder recommendations.
        config: Pipeline configuration with 'alerts_output_path'.
    """
    # Add alert timestamp for tracking
    timestamped = alerts.withColumn("alert_generated_at", F.current_timestamp())

    # Write as Delta — append mode to preserve alert history
    output_path = config["alerts_output_path"]
    timestamped.write.format("delta").mode("append").save(output_path)

    # Log summary
    critical = alerts.filter(F.col("urgency") == "critical").count()
    total = alerts.count()
    print(f"✅ Stock alerts generated: {total} items ({critical} critical)")
