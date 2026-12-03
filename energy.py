import argparse

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession

TARGET = "Energy Consumption"
NUMERIC = ["Square Footage", "Number of Occupants", "Appliances Used", "Average Temperature"]
CATEGORIES = ["Building Type", "Day of Week"]


def read_energy(spark, path):
    data = spark.read.option("header", True).option("inferSchema", True).csv(path)
    required = NUMERIC + CATEGORIES + [TARGET]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return data.select(*required)


def training_pipeline():
    indices = ["building_index", "day_index"]
    vectors = ["building_vector", "day_vector"]
    indexers = [
        StringIndexer(inputCol=name, outputCol=index, handleInvalid="keep")
        for name, index in zip(CATEGORIES, indices)
    ]
    encoder = OneHotEncoder(inputCols=indices, outputCols=vectors, dropLast=False)
    assembler = VectorAssembler(inputCols=NUMERIC + vectors, outputCol="features")
    regressor = LinearRegression(labelCol=TARGET, regParam=0.0, solver="l-bfgs",
                                 maxIter=500, tol=1e-12)
    return Pipeline(stages=[*indexers, encoder, assembler, regressor])


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate the building energy model")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("training_csv")
    train.add_argument("validation_csv")
    train.add_argument("model_path")
    predict = commands.add_parser("predict")
    predict.add_argument("test_csv")
    predict.add_argument("model_path")
    args = parser.parse_args()
    spark = SparkSession.builder.appName("CS643 building energy").getOrCreate()
    try:
        if args.command == "train":
            data = read_energy(spark, args.training_csv)
            partitions = max(8, spark.sparkContext.defaultParallelism)
            model = training_pipeline().fit(data.repartition(partitions))
            model.save(args.model_path)
            evaluation_path = args.validation_csv
        else:
            model = PipelineModel.load(args.model_path)
            evaluation_path = args.test_csv
        predictions = model.transform(read_energy(spark, evaluation_path))
        evaluator = RegressionEvaluator(labelCol=TARGET, metricName="rmse")
        print(f"RMSE = {evaluator.evaluate(predictions):.8f}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
