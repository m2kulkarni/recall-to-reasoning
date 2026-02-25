from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.tokens import DocumentTokenizer
from datatrove.data import DocumentsPipeline
import os
import getpass
USER = getpass.getuser()

def process_math(data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
    counter = 0
    for document in data:
        conversation_text = ""
        
        if isinstance(document.text, list):
            for conv in document.text:
                if isinstance(conv, dict) and 'value' in conv:
                    content = conv['value']
                    if isinstance(content, str):
                        # Remove special tags
                        content = content.replace('<|begin_of_solution|>', '')
                        content = content.replace('<|end_of_solution|>', '')
                        content = content.replace('<|begin_of_thought|>', '<think>')
                        content = content.replace('<|end_of_thought|>', '</think>')
                        content = content.strip()
                        
                        if content:
                            if conversation_text:
                                conversation_text += '\n\n' + content
                            else:
                                conversation_text = content
        
        if counter < 3:
            print(f"Rank {rank}, Document {counter} processed conversation text:\n{conversation_text}\n")
        counter = counter + 1
        document.text = conversation_text
        yield document

DATASET_NAME = "think-openthoughts-llama2"
# Use local cached path
# LOCAL_DATA_PATH = "/n/netscratch/pehlevan_lab/Lab/mkulkarni/cache/hub/datasets--open-thoughts--OpenThoughts-114k/snapshots/c689727544eecabaa074c04ac2d73ee06783c8e0/data"
LOCAL_DATA_PATH = "/n/netscratch/pehlevan_lab/Lab/mkulkarni/cache/hub/datasets--akahana--OpenThoughts-114k-math/snapshots/93496bb9b0bfba3ef34f77e921ad7660d5b6b75e/data"
TOKENIZER = "meta-llama/Llama-2-7b-hf"

N_TASKS_PER_NODE = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
NODES = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
RANK = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))

#N_TASKS_PER_NODE = min(N_TASKS_PER_NODE, 6)

DESTINATION = f"/n/netscratch/pehlevan_lab/Lab/{USER}/cache"

print(f"Running with {N_TASKS_PER_NODE} tasks per node, {NODES} nodes, and rank {RANK}")

reader = ParquetReader(
    data_folder=LOCAL_DATA_PATH,
    glob_pattern="*.parquet",
    text_key="conversations",  # Use conversations as text key
    id_key=None,
    read_metadata=True  # We need metadata to access conversations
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
