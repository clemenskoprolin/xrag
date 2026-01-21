from llama_cpp.server.app import create_app
from llama_cpp.server.settings import ServerSettings, ModelSettings
import uvicorn
import os
import config

if __name__ == "__main__":
    if not os.path.exists(config.LLAMA_MODEL_PATH):
        print("Model missing. Please download the .gguf file and set LLAMA_MODEL_PATH.")
        exit(1)

    print("Starting llam ...")
    app = create_app(
        server_settings=ServerSettings(host="0.0.0.0", port=8000),
        model_settings=[
            ModelSettings(
                model=config.LLAMA_MODEL_PATH,
                n_gpu_layers=-1,  # Metal acceleration
                n_ctx=4096
            )
        ]
    )
    uvicorn.run(app, host="0.0.0.0", port=8000)