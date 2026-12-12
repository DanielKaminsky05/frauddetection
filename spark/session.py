"""SparkSession factory that works both in Docker/Linux and natively on Windows."""

import glob
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()


def _configure_windows() -> None:
    """Point Spark at a local JDK and winutils (see scripts/setup_windows.ps1)."""
    if not os.environ.get("JAVA_HOME"):
        jdks = sorted(glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-*"))
        if jdks:
            os.environ["JAVA_HOME"] = jdks[-1]
    hadoop_home = REPO_ROOT / "tools" / "hadoop"
    if not os.environ.get("HADOOP_HOME") and hadoop_home.exists():
        os.environ["HADOOP_HOME"] = str(hadoop_home)
    if os.environ.get("HADOOP_HOME"):
        os.environ["PATH"] = str(Path(os.environ["HADOOP_HOME"]) / "bin") + os.pathsep + os.environ["PATH"]


def get_spark(app_name: str) -> SparkSession:
    if sys.platform == "win32":
        _configure_windows()
    # Make executors use the same interpreter as the driver (venv-safe).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    spark = (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "6g"))
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
