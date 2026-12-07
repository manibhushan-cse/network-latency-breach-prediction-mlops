"""Prefect orchestration. Run with: python -m src.flow"""
from prefect import flow, task
from .generate_data import main as generate
from .prepare import main as prepare
from .train import main as train

@task(name="generate-datasets")
def generate_task():
    generate()

@task(name="prepare-feature-store-and-splits")
def prepare_task():
    prepare()

@task(name="train-track-evaluate")
def train_task():
    train()

@flow(name="network-latency-mlops")
def network_latency_flow():
    generate_task()
    prepare_task()
    train_task()

if __name__ == "__main__":
    network_latency_flow()
