# models/

Download the model files from https://huggingface.co/Akbartus/Jeveration-Node-GGUF and put them here (each one is complete, guide-map networks included):

| File | Size | Needed |
|---|---|---|
| [`Jeveration-8bit.gguf`](https://huggingface.co/Akbartus/Jeveration-Node-GGUF/resolve/main/Jeveration-8bit.gguf) | 7.2 GB | yes (the default) |
| [`Jeveration-4bit-mix.gguf`](https://huggingface.co/Akbartus/Jeveration-Node-GGUF/resolve/main/Jeveration-4bit-mix.gguf) | 6.0 GB | optional, appears in the page's model picker |

Another folder: `JEVERATION_MODELS=/path/to/folder npm start` (or `jeveration --models DIR`).
A separate `annotators.gguf` (older layout) is still used if a model file has no guide-map networks.
