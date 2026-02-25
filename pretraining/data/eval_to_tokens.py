from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.readers import HuggingFaceDatasetReader
from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from transformers import AutoTokenizer
import numpy as np
from pathlib import Path
import os

import getpass
USER = getpass.getuser()

def process_eval_data(data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
    for document in data:
        yield document

class TokenizeAndSave(PipelineStep):
    def __init__(self, output_file: str, tokenizer_name: str, max_samples: int):
        super().__init__()
        self.output_file = output_file
        self.tokenizer_name = tokenizer_name
        self.max_samples = max_samples
        self.tokenizer = None
        
    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        all_tokens = []
        count = 0
        print(f"Tokenizing and saving to {self.output_file}")
        for document in data:
            if count >= self.max_samples:
                break
            text = document.text.strip()
            if not text:
                continue
                
            tokens = self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=True,
                max_length=2048
            )
            
            if len(tokens) > 10:
                all_tokens.extend(tokens)
            count += 1
        
        if all_tokens:
            token_array = np.array(all_tokens, dtype=np.uint32)
            
            output_dir = Path(self.output_file).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            np.save(self.output_file, token_array)
        yield

# TOKENIZER = "meta-llama/Llama-3.2-1B-Instruct"
TOKENIZER = "meta-llama/Llama-2-7b-hf"

N_TASKS_PER_NODE = 1
NODES = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
RANK = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))

DESTINATION = f"/n/netscratch/pehlevan_lab/Lab/{USER}/cache/eval_npy"

print(f"Running with {N_TASKS_PER_NODE} tasks per node, {NODES} nodes, and rank {RANK}")

datasets_config = [
    {
        "name": "c4_en",
        "dataset": "allenai/c4",
        "dataset_options": {"name": "en", "split": "validation"},
        "text_key": "text",
        "max_samples": 10000,
        "output_file": f"{DESTINATION}/c4_en_validation_llama2.npy"
    },
    {
        "name": "wikitext_103",
        "dataset": "wikitext",
        "dataset_options": {"name": "wikitext-103-raw-v1", "split": "validation"},
        "text_key": "text",
        "max_samples": 5000,
        "output_file": f"{DESTINATION}/wikitext_103_validation_llama2.npy"
    },
    {
        "name": "imdb",
        "dataset": "imdb",
        "dataset_options": {"split": "train"},
        "text_key": "text",
        "max_samples": 5000,
        "output_file": f"{DESTINATION}/imdb_validation_llama2.npy"
    }
]

total_tokens = 0

for dataset_config in datasets_config:
    print(f"\n=== Processing {dataset_config['name']} ===")
    
    reader = HuggingFaceDatasetReader(
        dataset=dataset_config["dataset"],
        dataset_options=dataset_config["dataset_options"],
        text_key=dataset_config["text_key"],
        streaming=True,
        limit=dataset_config["max_samples"]
    )

    tokenizer_step = TokenizeAndSave(
        output_file=dataset_config["output_file"],
        tokenizer_name=TOKENIZER,
        max_samples=dataset_config["max_samples"]
    )

    dist_executor = LocalPipelineExecutor(
        pipeline=[
            reader,
            process_eval_data,
            tokenizer_step,
        ],
        tasks=N_TASKS_PER_NODE * NODES,
        workers=-1,
        logging_dir=f"{DESTINATION}/logs/datatrove/{dataset_config['name']}_eval",
        # local flags
        local_tasks=N_TASKS_PER_NODE,
        local_rank_offset=RANK * N_TASKS_PER_NODE,
        start_method="fork",
        skip_completed=False,
    )
    dist_executor.run()