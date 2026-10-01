# Fine-tuning the decision model

This application runs [Laya](https://github.com/NandhaKishorM/laya) locally. The Rust service
does inference; fine-tuning is a separate Python workflow, and the resulting checkpoint has to be
packaged into the executable at build time. The repository includes a deliberately small CPU
example at [`python/finetune.py`](../python/finetune.py), run with `mise run finetune`; it trains
the decision heads on a tiny sample to provide an editable starting point, not a production model.
The task runs `cargo check` first so the existing build setup provisions the pinned Laya environment
and base model before installing the dataset library and starting the script. On a fresh checkout,
that first step downloads and packages several GB as described in the README.

## Start with the Laya training notebook

For a working end-to-end example, use Laya's
[typed-decisions fine-tuning notebook](https://github.com/NandhaKishorM/laya/blob/main/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb).
It demonstrates preparing labeled decision examples, training from the English Laya checkpoint
with two Kaggle T4 GPUs, fitting confidence calibration, and saving/evaluating the resulting
checkpoint. The notebook uses the
[LocalLLaMA/typed-decisions dataset](https://huggingface.co/datasets/LocalLLaMA/typed-decisions);
it is an example dataset, not a requirement. Check the notebook and dataset licenses and
provenance before using them.

The notebook expects Kaggle Internet access to fetch dependencies, data, and the base checkpoint,
and a `GPU T4 x2` accelerator. Fine-tuning needs substantially more compute and memory than
running this app's CPU inference worker. For another domain, replace the notebook's dataset and
preprocessing with examples representative of your task, while preserving Laya's typed decision
format (`choice`, `score`, or `noul`) and its target-label conventions.

## Prepare a useful dataset

- Use examples that reflect the real inputs, decision categories, and wording the service will see.
- Keep a separate held-out evaluation set. Do not train on it or use it to select settings; use it
  to compare the fine-tuned model with the original checkpoint.
- Check labels and class coverage, especially for rare but important choices. Record the data
  source, license, and any filtering or transformations.
- Evaluate both decision quality and confidence calibration. A model that improves average
  accuracy can still be poorly calibrated or regress on a minority category.

The local `mise run finetune` example limits itself to 32 labeled question items and one epoch by
default, freezes the encoder, and writes `.models/laya-finetuned/`. Change `MAX_ITEMS`, `EPOCHS`,
`LEARNING_RATE`, or `OUTPUT_DIR` in `python/finetune.py` to experiment. It does not fit new
calibration temperatures or evaluate a held-out set; do those before using a result beyond a
learning experiment.

For a `choice` decision, each example needs the candidate choices and the correct target. `score`
and `noul` questions use their corresponding ordered levels or boolean targets. See the notebook
for the concrete dataset preprocessing and training-item format expected by its training loop.

## Use the fine-tuned checkpoint in this application

The executable embeds the checkpoint while `build.rs` is running. At present,
[`python/provision_laya.py`](../python/provision_laya.py) downloads a fixed repository and revision
(`convaiinnovations/laya` at the commit in `build.rs`) and verifies its files against that upstream
revision. The application does not load a checkpoint path or Hugging Face model ID at runtime.

To package your own fine-tuned checkpoint:

1. Save the complete Laya checkpoint, not just the weights. The runtime expects `model.safetensors`,
   `rl_agent_config.json`, `encoder/config.json`, and the tokenizer files under `tokenizer/`.
2. Publish the checkpoint to a repository/revision you control, or arrange for those files to be
   placed in the build's `.models/laya/` directory.
3. Update `python/provision_laya.py` and `build.rs` to identify the new checkpoint and immutable
   revision. Update the provisioning integrity checks to verify against that checkpoint's metadata;
   the current checks intentionally compare files with the upstream base model and will reject
   changed fine-tuned weights.
4. Rebuild the executable on the target OS and architecture. Run `cargo clean` before rebuilding
   when reusing this checkout: the build script caches the packaged bundle and its ID does not
   currently include the contents of `.models/laya/`.
5. Start the rebuilt executable and exercise its supported decisions against representative inputs.
   Confirm outputs and confidence values against your held-out evaluation results.

Keep the original checkpoint and training/evaluation artifacts so results can be reproduced. Treat
the resulting executable as containing the model weights: distribute it only where the checkpoint
and training-data licenses permit.

## What fine-tuning changes here

The worker currently defines the built-in decision prompts and their choice/score structure in
[`python/laya_worker.py`](../python/laya_worker.py). Fine-tuning changes model behavior for inputs
to those questions; it does not automatically add new API decision types or replace those
question definitions. The web form and API currently accept `support_route`, `sentiment`, `urgency`,
and `classify`. To add a new decision type, update the worker's question mapping and the Rust-side
request validation/UI as well as training and evaluating a suitable checkpoint.

For adaptation that does not require changing model weights, the app's `classify` decision already
accepts custom choices per request. See the [API examples in the README](../README.md#api).
