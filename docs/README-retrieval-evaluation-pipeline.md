
## Retrieval Evaluation Pipeline 

Steps:
1. Prepare dataset with queries and documents.
2. Create `config.yaml` with pipeline parameters.
3. Run the pipeline.
4. Check results.

### Example of Results
The results will be saved in a JSON file specified in the configuration file.
The positions array contains the rank positions of the correct document for each query in the dataset.
- 0 indicates that the correct document was the top result.
- 100 indicates that the correct document was not found in the top 100 results.

```json
{
    "recall@K": {
        "1": 0.329393468118196,
        "3": 0.5150855365474339,
        "5": 0.5931570762052877,
        "10": 0.6877138413685847,
        "25": 0.792846034214619,
        "50": 0.8612752721617418,
        "100": 0.9057542768273716
    },
    "max_K": 100,
    "positions": [
        0,
        3,
        3,
        0,
        32,
        100,
        25,
        ...,
        7,
        46
    ]
}
```





### Preparing the Dataset

Dataset can be either in JSON or JSONL format.
Create a JSON/JSONL files with identification column (i.e. `doc_id`), and the text columns for questions and documents to match the embeddings (i.e. `question` and `page_content`).

Example of questions file in JSON format:

````json
[
    {
        "doc_id": "001ffb21-6c02-4972-9d60-e599c369bb34", 
        "question": "\u00bfCu\u00e1l es el precio del Men\u00fa Pr\u00e9mium ...", 
        "answer": "...."
    }, 
    {
        "doc_id": "001ffb21-6c02-4972-9d60-e599c369bb34", 
        "question": "\u00bfQu\u00e9 incluye el Men\u00fa Pr\u00e9mium ... ", 
        "answer": "..."
    }, 
    ...
]
````

Example of documents file in JSONL format:

````jsonl
{"doc_id":"4846ff55-e28a-433a-b979-ed29d0351a42","page_content":"..."}
{"doc_id":"846b90cb-bd11-46e8-a074-d4b6d2db437e","page_content":"..."}
{"doc_id":"947f5c68-f091-46d1-bc4b-498d2ae569b9","page_content":"..."}
....
````

Define `pipeline` configuration in `config-eval-retrival.yaml` file as follows:

```yaml
pipeline:
  ds_queries:
    data_files: ${data_dir}/qa_pairs-v3.json

  ds_docs:
    data_files: ${data_dir}/retrieval_evaluation_docs-vdb-v3.jsonl

  query_col: question
  docs_col: page_content
  
  query_doc_id_col: doc_id
  docs_doc_id_col: doc_id
```

### Prepare the Configuration file

Define the configuration file `config-eval-retrival.yaml` with the following content:

Pipeline attributes:
- model
- ds_queries
- ds_docs
- query_col
- query_id_col
- corpus_col
- doc_id_col

See example below:

```yaml

# >>> python src/run_pipeline.py --config-name=config-eval-retrival
config_id: renfe_qa_retrieval-eval_v1-MN5

model_id: BAAI/bge-m3
# models_dir: ${oc.env:GPFS_MODELS_REGISTRY_PATH}
models_dir: /gpfs/projects/bsc88/hf-models/
model_path: ${models_dir}/${model_id}
model_name: BAAI__bge-m3


root_dir: ${oc.env:HOME}/12-angry-models/
data_dir: ${root_dir}/data_temp
results_dir: ${root_dir}/results/

pipeline:

  _target_: src.pipeline.retrieval_evaluation.RetrievalEvaluationPipeline
  save_path: ${results_dir}/retrieval_evaluation_results.json

  ds_queries:
    _target_: datasets.load_dataset
    path: json
    split: train
    data_files: ${data_dir}/qa_pairs-v3.json

  ds_docs:
    _target_: datasets.load_dataset
    path: json
    split: train
    data_files: ${data_dir}/retrieval_evaluation_docs-vdb-v3.jsonl

  query_col: question
  query_id_col: doc_id
  corpus_col: page_content
  doc_id_col: doc_id

  model:
    _target_: sentence_transformers.SentenceTransformer
    model_name_or_path: ${model_path}

  Ks: [1,3,5,10,25,50,100]
  
```




### Running the Pipeline

To run the retrieval evaluation pipeline, use the following command:

```bash
python src/run_pipeline.py --config-name=config-eval-retrival
```
                 query_col:str = "question", 
                 corpus_col:str = "page_content",



