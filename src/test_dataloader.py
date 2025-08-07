
# Setup logging and project-root (easy import custom modules)
import json
import logging
from time import sleep

from termcolor import cprint
import rootutils
log = logging.getLogger(__name__)

project_root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


print(f"Project root: {project_root}")
# Import necessary libraries
import hydra
from omegaconf import DictConfig

# Import custom modules
from src.utils.hydra import print_config


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    log.info("Starting dataloader ...")

    # Print the config tree
    print_config(cfg.dataloader, color="yellow")

    # # Dataloader
    dataloader = hydra.utils.instantiate(cfg.dataloader)
    
    # Iterate dataloader and process each document
    max_docs = 10
    for i, (doc_id, doc) in enumerate(dataloader):
        print(f"Document ID: {doc_id}, Document: ")
        cprint(type(doc), "yellow")
        print("=" * 100)
        # print(json.dumps(doc, indent=2, ensure_ascii=False))
        
        
        sleep(0.5)
        if i >= max_docs - 1:
            break

    
    # # # Instantiate the LLM
    # llm = hydra.utils.instantiate(cfg.llm)

    # # Initialize the pipeline with the configuration and LLM and generate responses
    # pipeline = hydra.utils.instantiate(cfg.pipeline, llm=llm, dataloader=dataloader)
    # pipeline.process_data()

    # Finish processing
    # log.info(f"Processed {len(pipeline.json_responses['responses'])} documents.")


if __name__ == "__main__":
    main()
