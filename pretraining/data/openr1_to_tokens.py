from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.tokens import DocumentTokenizer
from datatrove.data import DocumentsPipeline
import os
import argparse
import getpass
USER = getpass.getuser()


def process_math(data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
    # counter = 0
    start_prompt = "Return your final response within \\boxed{}. "
    for document in data:
        q = document.text
        for generation in document.metadata["generations"]:
            # remove <think> and </think> tags ?
            # generation = generation.replace("<think>", "").replace("</think>", "")
            for seg in generation.split('<think>')[1:]:  # iterate per <think>…</think>solution pair
                document.text = start_prompt + q + '\n\n<think>' + seg
                # if counter < 5:
                #     print(f"Rank {rank}, Document {counter} processed generation:\n{document.text[:300]}\n...\n{document.text[-300:]}\n")
                #     print(f"{document.text.count('<think>')} <think> tags and {document.text.count('</think>')} </think> tags\n")
                # counter = counter + 1
                yield document

DATASET_NAME = "think-openr1-math-llama2"
LOCAL_DATA_PATH = "/n/netscratch/pehlevan_lab/Lab/mkulkarni/cache/hub/datasets--open-r1--OpenR1-Math-220k/snapshots/e4e141ec9dea9f8326f4d347be56105859b2bd68/data"
# TOKENIZER = "meta-llama/Llama-3.2-1B-Instruct"
TOKENIZER = "meta-llama/Llama-2-7b-hf"

N_TASKS_PER_NODE = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
NODES = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
RANK = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))

DESTINATION = f"/n/netscratch/pehlevan_lab/Lab/{USER}/cache"

print(f"Running with {N_TASKS_PER_NODE} tasks per node, {NODES} nodes, and rank {RANK}")

reader = ParquetReader(
    data_folder=LOCAL_DATA_PATH,
    glob_pattern="*.parquet",
    text_key="problem",
    id_key="uuid",
    read_metadata=True
)

dist_executor = LocalPipelineExecutor(
    pipeline=[
        reader,
        process_math,
        DocumentTokenizer(
            output_folder=f"{DESTINATION}/{DATASET_NAME}-tokenized",
            tokenizer_name_or_path=TOKENIZER,
            eos_token="</s>",
            shuffle_documents=True,
            seed=0,
        ),
    ],
    tasks=N_TASKS_PER_NODE * NODES,
    workers=-1,
    logging_dir=f"{DESTINATION}/logs/datatrove/{DATASET_NAME}",
    # local flags
    local_tasks=N_TASKS_PER_NODE,
    local_rank_offset=RANK * N_TASKS_PER_NODE,
    start_method="fork",
    skip_completed=False,
)
dist_executor.run()
