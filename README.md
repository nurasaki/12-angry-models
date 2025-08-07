

### Setup project

```shell
pip install -r requirements.txt
```


#### Configuration

Setup `config/config.yaml` with your environment variables and model configurations.

- llm.base_url: URL of the LLM service
- llm.model_id: Model identifier (e.g., `llama3.2:1b`)
- system_prompt: Path to the system prompt TXT file 
- user_prompt_template: Template for user prompts in f-string format (e.g., `"Here is a text that .... {}"` the text will be inserted in the `{}` placeholder)
- dataloader.data_source: Path to the vectorstore data source
- pipeline.save_path: Path to save the generated data

> Absolute paths are recommended for `save_path` and `data_source` to avoid issues with relative paths in different environments.


```yaml
config_id: config_renfe_llama32_1b_v1

llm:
  _target_: src.llms.llms.LLM
  
  base_url: "http://localhost:8080/v1/"
  model_id: Deepseek-v3

#   base_url: "http://localhost:11434/v1/"
#   model_id: llama3.2:1b

  api_key: ${oc.env:HF_TOKEN, HF_xxx}
  chat_params:
    max_tokens: 800
    temperature: 0.15
    top_p: 0.9
    stream: False
  
  
  system_prompt: ${oc.env:INNOVATION_ROOT}/12-angry-models/prompts/renfe/qa_generation-eng-v0.txt
  user_prompt_template: "{}"


dataloader:
  _target_: src.dataloader.dataloader.VectorstoreLoader
  data_source: ${oc.env:RENFE_DATA_DIR}/vectorstore/vdb-renfe-pdf-nanonets-v2

pipeline:
  _target_: src.pipeline.data_generation.DataGenerationPipeline
  save_path: ${oc.env:RENFE_DATA_DIR}/generated/${config_id}__${llm.model_id}.json
```


### Execute script

```shell
python src/generate.py
```