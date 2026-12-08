---
layout: technical
og_image: "/assets/img/tinyjxllm-p2-social.png"
title: LLMs in JAX from scratch - Part 2
permalink: /blog/2026/tinyjxllm-p2/
description: Profiling JAX code, mixed precision, and results.
date: 2026-12-05
tags: llm
giscus_comments: true
featured: true
mermaid:
  enabled: true
  zoomable: true
code_diff: true
map: true
chart:
  chartjs: true
  echarts: true
  vega_lite: true
tikzjax: true
typograms: true
authors:
  - name: Amine Andam
    affiliations:
      name: UM6P
bibliography: 2026-12-05-tinyjxllm-p2.bib
toc:
  - name: Profiling JAX code
    subsections:
      - name: Estimating FLOPs and memory
      - name: Profiling basics
      - name: Annotating the code
      - name: Start and end the profiler
      - name: Our annotations
      - name: Reading the traces
  - name: Mixed precision training
    subsections:
      - name: The training steps
      - name: Our implementation
  - name: Results
    subsections:
      - name: Loss comparison
      - name: Training time
      - name: cuDNN
      - name: Generated examples
  - name: What is next?
---

The goal of the second part of our series "Build LLMs in JAX from scratch" is to optimize our code from part 1. First, we will learn how to profile JAX code using Xprof. We will show how to prepare the code for profiling. Then we will explain how to use and interpret the profiling traces. Later, we will introduce some optimizations for our code.

Then, we will cover mixed precision training.

## Profiling JAX code

### Estimating FLOPs and memory

Before recording traces, we can get a quick estimate of the FLOPs and memory needed by one training step. We use `cost_memory_analysis` from `transformer.py` for this. It compiles our jitted `train_step` for the inputs we give it, then asks the compiled function for these estimates:

```python
def cost_memory_analysis(train_step, args):
    compiled = train_step.lower(*args).compile()
    cost = compiled.cost_analysis()
    mem = compiled.memory_analysis()
    args_mem = mem.argument_size_in_bytes / 1024**3
    out_mem = mem.output_size_in_bytes / 1024**3
    alias_mem = mem.alias_size_in_bytes / 1024**3
    temp_size = mem.temp_size_in_bytes / 1024**3
    total_size = args_mem + out_mem + temp_size - alias_mem
    print(f"FLOPs: {cost['flops']:.2f}")
    print(f"Bytes accessed: {cost['bytes accessed']/ (1024**3):.2f} GiB")
    print(
        f"Memory: total {total_size:.2f} | "
        f"temp {temp_size:.2f} | "
        f"args {args_mem:.2f} | "
        f"out {out_mem:.2f} GiB"
    )
```

Here is how to read the output:

- **FLOPs:** the estimated number of floating-point operations for one training step.
- **Bytes accessed:** the estimated amount of data read and written by the compiled operations. The same buffer can be accessed several times, so this can be much larger than the memory needed to hold the arrays.
- **`args`:** memory for the inputs: the model, optimizer state, and batch.
- **`out`:** memory for the outputs: the updated model, optimizer state, and returned metrics.
- **`temp`:** memory for temporary buffers used during the computation.
- **`total`:** estimated memory after accounting for shared input and output buffers: `args + out + temp - alias`. We subtract `alias` to avoid counting shared memory twice.

The sizes are printed in GiB. These are compiler estimates, and they can differ across hardware and JAX/jaxlib versions because the compiled operations and memory allocation can differ. For example, all three runs below use a model with 22,696,448 parameters:

| Statistic            | RTX GPU         | M1 CPU          | T4 GPU        |
| -------------------- | --------------- | --------------- | ------------- |
| FLOPs                | 827,360,477,184 | 920,126,750,720 | 5,278,915,584 |
| Bytes accessed (GiB) | 17.95           | 30.68           | 12.48         |
| `total` memory (GiB) | 2.44            | 4.20            | 2.44          |
| `temp` memory (GiB)  | 2.18            | 3.95            | 2.18          |
| `args` memory (GiB)  | 0.25            | 0.25            | 0.25          |
| `out` memory (GiB)   | 0.25            | 0.25            | 0.25          |

In these runs, `args` and `out` match, while the FLOPs, bytes accessed, and temporary memory estimates differ.

In `training.py`, we call this after loading the first batch and before calling `train_step`. We only need to do it once:

```python
if t == 1:
    cost_memory_analysis(train_step, (model, optim_state, x, y))
```

This gives us compiler estimates without running the training step. The compilation itself can take time, which we will see later in the trace.

### Profiling basics

The goal of profiling is to get an idea of where time and memory are spent during program execution. Basically, we do this by recording traces of the program: which functions are called and which code blocks are executed, on which device, for how long, and how much memory they use.

The figures below show examples of the traces we want to obtain. They let us inspect what runs on the GPU and what runs on the CPU. Time runs from left to right, and the width of each event shows its duration.

In the GPU trace, we can follow the computations associated with the model. The annotated regions identify the forward and backward passes (`forward_backward`), the `TransformerLM`, a `TransformerBlock`, and its `MultiHeadSelfAttention` computations, including the key, query, and value projections. We can also identify the parameter update phase (`update`). These labels help us connect the GPU operations to the corresponding parts of our code.

<figure class="l-page" id="gpu-trace-example">
  <a href="{{ 'assets/img/tinyjxllm/p2/example_gpu_trace.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/example_gpu_trace.png' | relative_url }}" alt="GPU trace showing annotated transformer computations, the forward and backward pass, and the parameter update phase" style="display: block; width: 100%; height: auto;" loading="lazy">
  </a>
  <figcaption>Example GPU trace: model computations and the parameter update phase. Click the figure to view it at full size.</figcaption>
</figure>

The CPU trace shows work running on the CPU. Here, we can see logging (`log_write`), waiting for the GPU (`eval_wait`), and evaluation (`evaluate_step`), including data loading (`eval_load`). We can also see the CPU calls that launch computations on the GPU.

<figure class="l-page">
  <a href="{{ 'assets/img/tinyjxllm/p2/example_cpu_trace.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/example_cpu_trace.png' | relative_url }}" alt="CPU trace showing logging, waiting for GPU results, and evaluation with data loading and GPU dispatch" style="display: block; width: 100%; height: auto;" loading="lazy">
  </a>
  <figcaption>Example CPU trace: logging, waiting for GPU results, and evaluation. Click the figure to view it at full size.</figcaption>
</figure>

#### Annotating the code

To obtain traces like those in the figures above, we first need to annotate our code: give names to the functions and code blocks we want to recognize in the traces.

JAX provides a set of functions to do this. A useful way to think about them is to separate the annotations we use inside jitted functions to label GPU computations from those we use around CPU functions and code blocks. These rules of thumb help us choose which function to use:

| What to annotate | GPU trace                          | CPU trace                          |
| ---------------- | ---------------------------------- | ---------------------------------- |
| Entire function  | `jax.named_call`                   | `jax.profiler.annotate_function`   |
| Code block       | `jax.named_scope`                  | `jax.profiler.TraceAnnotation`     |
| Training step    | `jax.profiler.StepTraceAnnotation` | `jax.profiler.StepTraceAnnotation` |

If we put the CPU annotations inside a jitted function, they run when JAX traces the Python code for compilation. They may appear in the CPU trace during that stage, but they do not add names to the GPU trace or run again on each compiled call. Below, we provide some examples.

**1. `jax.named_call`: name an entire function.**

For example, we can decorate the `__call__` method of the `Linear` layer to give its GPU computations the name `Linear`:

```python
@partial(jax.named_call, name="Linear")
def __call__(self, x):
    x = x @ self.weight.T
    if self.use_bias:
        x = x + self.bias
    return x
```

In the figure below, `Linear` appears inside both `FeedForward` and `MultiHeadSelfAttention`. In attention, we can see a `Linear` call under each of `key`, `query`, and `value`.

<figure class="l-page">
  <a href="{{ 'assets/img/tinyjxllm/p2/example_linear_trace.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/example_linear_trace.png' | relative_url }}" alt="GPU trace showing Linear calls inside FeedForward and the key, query, and value projections of MultiHeadSelfAttention" style="display: block; width: 100%; height: auto;" loading="lazy">
  </a>
  <figcaption>Linear calls inside the feed-forward and attention layers.</figcaption>
</figure>

**2. `jax.profiler.annotate_function`: name a CPU function.**

We can use this for CPU functions, such as data loading. For example, decorating `data_loading` adds its name to the CPU trace:

```python
@jax.profiler.annotate_function
def data_loading(data, batch_size, context_length, rng):
    starts = rng.integers(0, len(data) - context_length, size=batch_size)
    idx = starts[:, None] + np.arange(context_length + 1)
    window = np.asarray(data[idx], dtype=np.int32)
    return jnp.asarray(window[:, :-1]), jnp.asarray(window[:, 1:])
```

**3. `jax.named_scope`: name a code block.**

This works like `named_call`, but for a block of code. For example, we can name the query, key, and value projections and the attention computation:

```python
def __call__(self, x, token_positions=None):
    with jax.named_scope("MultiHeadSelfAttention"):
        with jax.named_scope("query"):
            query = rearrange(self.w_query(x), "... seq (h d) -> ... seq h d", h=self.num_heads)
        with jax.named_scope("key"):
            key = rearrange(self.w_key(x), "... seq (h d) -> ... seq h d", h=self.num_heads)
        with jax.named_scope("value"):
            value = rearrange(self.w_value(x), "... seq (h d) -> ... seq h d", h=self.num_heads)
        if self.rope:
            if token_positions is None:
                token_positions = jnp.arange(x.shape[-2])
            token_positions = token_positions[..., :, None]
            query = self.rope(query, token_positions)
            key = self.rope(key, token_positions)
        with jax.named_scope("attention"):
            out = jax.nn.dot_product_attention(query=query, key=key, value=value, is_causal=True)
        with jax.named_scope("out"):
            out = rearrange(out, "... seq h d -> ... seq (h d)")
            return self.w_output(out)
```

The scopes form a hierarchy. The `query`, `key`, `value`, and `attention` scopes are inside `MultiHeadSelfAttention`, so they appear inside it in the trace. We can see this in the [GPU figure above](#gpu-trace-example): `key`, `query`, and `value` are inside `MultiHeadSelfAttention`, and each contains a `Linear` call.

Another example is separating the forward and backward pass from the parameter update:

```python
@jax.jit
def train_step(model, optim_state, x, y):
    with jax.named_scope("train_step"):
        with jax.named_scope("forward_backward"):
            loss, grads = jax.value_and_grad(loss_fn)(model, x, y)
        with jax.named_scope("update"):
            model, optim_state = optim_update(model=model, grad=grads, state=optim_state)
    return model, optim_state, loss
```

**4. `jax.profiler.TraceAnnotation`: name a CPU code block.**

We can use this for CPU code blocks, such as logging. For example, we can name the block that gets the loss from the GPU `log_device` and the block that passes it to the logger `log_write`:

```python
with jax.profiler.TraceAnnotation("log_device"):
    loss_host = jax.device_get(loss)
with jax.profiler.TraceAnnotation("log_write"):
    logger.log("train/loss", float(loss_host), t)
```

**5. `jax.profiler.StepTraceAnnotation`: mark training steps.**

We can use this in a training loop, outside the jitted function, to label each iteration with its step number:

```python
for t in range(1, num_iterations + 1):
    with jax.profiler.StepTraceAnnotation("train", step_num=t):
        x, y = data_loading(train_data, batch_size, context_length, rng)
        model, optim_state, loss = train_step(model, optim_state, x, y)
```

We can then identify each step in the CPU and GPU traces. For example, the figure below shows `train 6` through `train 9`. Each labeled region corresponds to one training iteration.

<figure class="l-page">
  <a href="{{ 'assets/img/tinyjxllm/p2/example_train_trace.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/example_train_trace.png' | relative_url }}" alt="Trace showing training iterations labeled train 6, train 7, train 8, and train 9" style="display: block; width: 100%; height: auto;" loading="lazy">
  </a>
  <figcaption>Training iterations labeled with StepTraceAnnotation.</figcaption>
</figure>

### Start and end the profiler

In practice, we only need to record a few training steps, since training repeats the same operations. JAX provides two functions for this: `jax.profiler.start_trace` starts recording, and `jax.profiler.stop_trace` stops it and saves the trace.

<span class="article-gotcha">GOTCHA</span> **We must always use `jax.block_until_ready` before starting and before stopping the profiler.** JAX runs asynchronously, which means Python can move on while the GPU is still working. Without these waits, we could record work from previous steps or stop recording before the GPU finishes the steps we want to profile.

Here is how we record one training step: we wait for the previous work to finish, start the profiler, and run `train_step`. Once its outputs are ready, we stop recording and save the trace in `log_dir`:

```python
jax.block_until_ready((model, optim_state))
jax.profiler.start_trace(log_dir)
model, optim_state, (loss, grad) = train_step(model, optim_state, x, y)
jax.block_until_ready((model, optim_state, loss, grad))
jax.profiler.stop_trace()
```

### Our annotations

Here, we detail the modifications we made to prepare our code for profiling. We start with the code in `training.py`, which contains the training loop. The code window below shows our training script before and after adding profiling:

<div class="article-comparison article-comparison--full" role="group" aria-label="Training script before and after adding profiling">
  <section class="article-code-pane" data-code-label="Before · training.py" aria-label="Training script before profiling">
    {{ site.data.tinyjxllm_p2_profiling.before | markdownify }}
  </section>
  <section class="article-code-pane" data-code-label="After · training.py" aria-label="Training script after profiling">
    {{ site.data.tinyjxllm_p2_profiling.after | markdownify }}
  </section>
</div>

In a nutshell, we did the following:

1. **Profiling arguments:** We add arguments to enable recording (`--profile`), decide when to start recording (`--profile_start`), and select how many training steps to record (`--profile_iterations`).

2. **Recording:** To get complete GPU annotations, we first need to disable the XLA flag `xla_gpu_enable_command_buffer`; otherwise, the trace will not be informative. This should be done before importing JAX and only when profiling, as it may negatively affect training speed. Inside the training loop, we record the selected steps with `start_trace` and `stop_trace`, waiting at both ends with `block_until_ready`. Depending on the GPU, we may need to use the commented-out options on lines 96–100 and line 109 to get informative traces. In my case, I only needed those options when I used T4 GPUs (i.e., on Google Colab). These options are not needed for RTX GPUs (in fact, using them results in an error).

3. **GPU annotations:** Jitted functions such as `loss_fn` and `train_step` already carry their function names in the trace, so we do not need to explicitly annotate them. Inside `train_step`, we use `jax.named_scope` to distinguish `forward_backward` from `update`.

4. **CPU annotations:** We use `jax.profiler.TraceAnnotation` to annotate CPU-related code blocks, such as `lr_scheduler` and `log_write`. We use `@partial(jax.profiler.annotate_function, name="evaluate_step")` for the evaluation function.

Helpers such as `save_checkpoint`, `global_norm`, and `clip_grads` are annotated in their respective files. Notably, `global_norm` and `clip_grads` are annotated using `named_call`, as they run on the GPU:

```python
@jax.named_call
def global_norm(grad):
    ...
@jax.named_call
def clip_grads(grad, max_grad, eps=1e-6, norm=None):
    ...
@jax.profiler.annotate_function
def cosine_annealing(t, lr_max, lr_min, t_warmup, t_final):
    ...
@jax.profiler.annotate_function
def save_checkpoint(path, model, optim_state, extra: dict, params_only=False):
    ...
@jax.profiler.annotate_function
def data_loading(data: Any, batch_size: int, context_length: int, rng):
    ...
```

<span class="article-gotcha">GOTCHA</span> We should be careful when annotating code blocks that have generators (e.g., `yield`). For example, we use a generator to go through the evaluation dataset. If the annotation context manager has a generator inside it, the profiler will record only its creation (i.e., the first call), not each batch load. We put `TraceAnnotation` inside the generator loop and keep `yield` outside it. This gives one event per batch rather than one event per creation.

```python
def iterate_eval_data(data, batch_size: int, context_length: int):
    starts = np.arange(0, len(data) - context_length, context_length)
    for i in range(0, len(starts), batch_size):
        with jax.profiler.TraceAnnotation("eval_load"):
            idx = starts[i : i + batch_size, None] + np.arange(context_length + 1)
            window = np.asarray(data[idx], dtype=np.int32)
            x, y = jnp.asarray(window[:, :-1]), jnp.asarray(window[:, 1:])
        yield x, y
```

Next, we annotate the neural network layers in `transformer.py`. To avoid annotating each layer's `__call__` manually, we add `jax.named_call` to the `auto_pytree_with_keys` decorator. It uses the class name to annotate each layer automatically. The only additional annotations are inside `MultiHeadSelfAttention`, where we add `jax.named_scope` for `query`, `key`, `value`, `attention`, and `out`. These names appear under `MultiHeadSelfAttention` in the GPU trace.

<div class="article-comparison article-comparison--full" role="group" aria-label="Transformer code before and after adding profiling annotations">
  <section class="article-code-pane" data-code-label="Before · transformer.py" aria-label="Transformer before profiling annotations">
    {{ site.data.tinyjxllm_p2_profiling.transformer_before | markdownify }}
  </section>
  <section class="article-code-pane" data-code-label="After · transformer.py" aria-label="Transformer after profiling annotations">
    {{ site.data.tinyjxllm_p2_profiling.transformer_after | markdownify }}
  </section>
</div>

### Reading the traces

Now we can profile our code. We want to understand where the time and memory go, check for unexpected compilation, and find things we could improve. We choose a recording window that includes training, logging, evaluation, and checkpointing, so we can inspect each part of the training loop.

We record 15 steps (`--profile_iterations=15`), starting at step 1 (`--profile_start=1`). Starting at the first step includes compilation, so we can see how much of the initial delay comes from preparing the code to run. We log every 10 steps (`--log_every=10`), evaluate every 5 steps (`--eval_every=5`), and save the weights every 15 steps (`--save_every=15`). This gives us one logging event, three evaluations, and one checkpoint. We deliberately include several evaluations for a reason that will become clear shortly.

We start with the GPU trace to get an overall view of the run:

<figure style="--article-figure-width: 1400px;" id="full-training-trace">
  <a href="{{ 'assets/img/tinyjxllm/p2/gpu_trace_1.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/gpu_trace_1.png' | relative_url }}" width="1863" height="396" alt="GPU trace of the first 15 steps." loading="lazy">
  </a>
  <figcaption>GPU trace of the first 15 steps.</figcaption>
</figure>

Four large blocks stand out: `train 1`, `train 5`, `train 10`, and `train 15`. The other training steps are also present in the trace, but they are too short to see without zooming. Zooming in reveals some of the hidden steps.

<figure style="--article-figure-width: 1400px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/other_training_steps.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/other_training_steps.png' | relative_url }}" width="1510" height="390" alt="Zooming in reveals the shorter training steps." loading="lazy">
  </a>
  <figcaption>Zooming in reveals the shorter training steps.</figcaption>
</figure>

#### The first training step

We start with `train 1`, the largest block, which lasts about 18 seconds. Looking inside it, we see long gaps in the GPU activity. Most of those 18 seconds are therefore spent on something other than using the GPU. The actual training takes place near the end and lasts only about 26 milliseconds. You can see this in the figure below: the tiny green block at the right edge of the left panel is the actual training. We zoom in on it in the right panel, where we can recognize the forward and backward passes.

<figure style="--article-figure-width: 1200px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/train1.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/train1.png' | relative_url }}" width="1345" height="768" alt="Annotated GPU trace contrasting the roughly 18-second first step with about 26 milliseconds of training computation near its end" loading="lazy">
  </a>
  <figcaption>The first step includes long gaps while compilation runs on the CPU. The enlarged region shows the training computation near the end.</figcaption>
</figure>

Since this is the first training step, the delay is due to compilation. JAX needs to compile `train_step` before it can execute it, and the GPU is idle while this happens. We check the CPU trace over the same interval to see whether this explains the gaps. A quick way to find compilation events is to search for `backend_compile_and_load` or `config-assigner`. These names are also useful later when checking for unexpected recompilation. In the CPU trace below, we can see them inside `train 1`, under `cost_memory_analysis`:

<figure style="--article-figure-width: 1400px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/train_compilation.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/train_compilation.png' | relative_url }}" width="1601" height="421" alt="CPU trace under train 1 showing cost_memory_analysis, backend_compile_and_load, and config-assigner for jit_train_step" loading="lazy">
  </a>
  <figcaption>CPU trace of train 1.</figcaption>
</figure>

This follows from where we placed `cost_memory_analysis` in the training loop. At `t == 1`, we call it before executing `train_step`. As we saw earlier, the helper first calls `train_step.lower(...).compile()` in order to get the cost and memory estimates. The compilation therefore appears inside the helper's CPU trace. We can zoom in further to see how the time is split between those operations. The next figure shows that compilation takes about 16.5 seconds out of the 18 seconds, while the calls to `cost_analysis()` and `memory_analysis()` take only milliseconds. Notably, the FLOP and memory estimates are cheap to obtain. Finally, most of the initial delay comes from compiling the training step.

<figure style="--article-figure-width: 1400px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/cpu_cost_mem.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/cpu_cost_mem.png' | relative_url }}" width="1576" height="317" alt="Compilation vs the cost and memory analysis." loading="lazy">
  </a>
  <figcaption>Compilation vs cost & memory analysis.</figcaption>
</figure>

Standard training steps, for example `train 4`, are shorter than the first one. In the figure below, we show the GPU and CPU traces of `train 4`. On the CPU, we see data loading followed by the calls that launch `train_step`. On the GPU, we see the forward and backward passes; the update events are too small to see. Notably, there are no gaps in the GPU trace.

<figure style="--article-figure-width: 760px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/train4.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/train4.png' | relative_url }}" width="893" height="1022" alt="Training step 4, with GPU computations above and CPU data loading and train_step dispatch below" loading="lazy">
  </a>
  <figcaption>Train 4: GPU trace above, CPU trace below.</figcaption>
</figure>

#### Evaluation steps

We return to the full GPU trace and look at the other large blocks. Their positions match the intervals we chose for evaluation, logging, and checkpointing:

- `train 5`: training + evaluation
- `train 10`: training + evaluation + logging
- `train 15`: training + evaluation + checkpointing

The `train 5` step takes longer than `train 10` and `train 15`, even though those later steps include logging or checkpointing as well as evaluation. That suggests the first evaluation is doing some work that the later ones do not repeat.

Compilation is again the first thing to check. My guess was that, since we had already used `loss_fn` during training as part of `train_step`, JAX would compile and cache each jitted function inside it separately. But it turns out that this is not the case, possibly because of fusion optimizations. Therefore, when we first call `loss_fn` directly, JAX has to compile it. We follow the CPU trace just after the training call at step 5 and find compilation events inside `evaluate_step` (the `config-assigner (jit_loss_fn)` event):

<figure style="--article-figure-width: 1400px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/loss_fn_fcomp.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/loss_fn_fcomp.png' | relative_url }}" width="11194" height="5925" alt="First compilation of loss_fn." loading="lazy">
  </a>
  <figcaption>First compilation of loss_fn.</figcaption>
</figure>

Following the whole evaluation reveals two compilations of `loss_fn`. The first happens when we evaluate the first batch. After that, we see batches being loaded repeatedly. Near the end, another compilation appears when we load the last batch. The last batch contains the remaining evaluation sequences, so it is smaller than the full batches and the input shape has changed. JAX compiles functions for particular input shapes, so it needs another compiled version for this smaller batch. This explains why compilation appears again after many calls.

<figure style="--article-figure-width: 1400px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/first_second_comp.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/first_second_comp.png' | relative_url }}" width="10263" height="4344" alt="Second compilation of loss_fn" loading="lazy">
  </a>
  <figcaption>Second compilation of loss_fn.</figcaption>
</figure>

#### Memory usage

So far, we have used the traces to understand where time is spent. We can now look at memory. To understand which functions contribute most to memory usage, we can use the **Memory Viewer** panel in TensorBoard. It is important to first select `jit_train_step` under **HLO Modules**. Memory Viewer provides many features that help us inspect memory usage. In particular, we can inspect the **HLO Ops at Peak Memory Allocation Time** charts. These show the "operations" that are taking place at peak memory usage. Each colored block represents an "operation":

<figure style="--article-figure-width: 1000px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/hlo_ops.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/hlo_ops.png' | relative_url }}" width="1124" height="421" alt="Peak memory." loading="lazy">
  </a>
  <figcaption>Peak memory.</figcaption>
</figure>

Hovering over a block reveals a lot of interesting information, mainly which line of code is responsible for that block. Two large buffers stand out; together, they account for 25% of peak memory. When we inspect their source information, both point to the loss function: one comes from `log_softmax` (line 385), and the other comes from `take_along_axis` (line 384). Both operations are in our loss function:

<figure style="--article-figure-width: 1400px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/loss_mem.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/loss_mem.png' | relative_url }}" width="9548" height="2673" alt="Memory usage of loss_fn" loading="lazy">
  </a>
  <figcaption>Memory usage of loss_fn.</figcaption>
</figure>

<figure style="--article-figure-width: 1000px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/source_loss_fn.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/source_loss_fn.png' | relative_url }}" width="982" height="237" alt="Source code of cross_entropy_loss showing log_softmax and take_along_axis" loading="lazy">
  </a>
  <figcaption>Source code of loss_fn.</figcaption>
</figure>

My expectation was that the attention mechanism would use most of the memory, rather than the loss function. We go back to the loss implementation to understand why this is the case.

```python
def cross_entropy_loss(logits: Array, targets: Array) -> Array:
    loss = -jnp.take_along_axis(
        jax.nn.log_softmax(x=logits, axis=-1), indices=targets[..., None], axis=-1
    ).mean()
    return loss
```

The code first applies `log_softmax` to the logits. This produces an array of shape `(B, T, V)`, containing a log-probability for every word in the vocabulary at every token position. We then use `take_along_axis` to select the target's log-probability for each token. The loss selects (and only needs) one value per token from that large `log_softmax` array.

Most of the log-probabilities we compute are never selected. We can avoid storing all these unused values by computing only what we need for the loss. For one token with logits <d-math>z</d-math> and target <d-math>y</d-math>, we can rewrite the loss as:

<d-math block class="mathjax_ignore">
\begin{aligned}
-\log p_y
&= -\log\left(\frac{e^{z_y}}{\sum_{v=0}^{V-1}e^{z_v}}\right) \\
&= \log\left(\sum_{v=0}^{V-1}e^{z_v}\right)-z_y \\
&= \mathrm{logsumexp}(z)-z_y.
\end{aligned}
</d-math>

We still use all the logits to compute `logsumexp`, but it returns only one value per token. We then select the target logit directly and subtract it. This gives us the same loss without creating the full log-probability array:

```python
def cross_entropy_loss(logits: Array, targets: Array) -> Array:
    logsumexp = jax.nn.logsumexp(logits, axis=-1)
    target_logits = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return (logsumexp - target_logits).mean()
```

The figure below shows how the new version avoids the full log-probability array.

<figure class="article-diagram" style="--article-figure-width: 1200px;">
  <a href="{{ 'assets/img/tinyjxllm/p2/loss_memory_comparison.svg' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/loss_memory_comparison.svg' | relative_url }}" width="1200" height="752" alt="Before and after comparison of cross-entropy loss. The top row marks the log-probability values that are computed but not selected. The bottom row computes logsumexp and target logits directly, then subtracts and averages them to obtain the loss." loading="lazy">
  </a>
  <figcaption>Old vs new loss.</figcaption>
</figure>

## Mixed precision training

Here, precision refers to the data type of arrays. In the literature, you can find the following naming conventions: double precision (float64, fp64), single precision (float32, fp32), and half precision (float16, fp16 or bfloat16, bf16). Mixed precision training is all about training mostly in half precision. fp32 uses 4 bytes for each value, while fp16/bf16 use half of that: 2 bytes. Reduced precision is useful because it lowers the storage requirements for training our models, lets us transfer more data, and can increase the FLOPs per second (i.e., faster matrix multiplication). By default, JAX creates floating-point arrays in fp32 precision. During training, the arrays we work with are the weights, activations, or gradients.

A floating-point number has three parts: a sign (positive or negative), an exponent, and a mantissa:

<figure class="article-diagram" style="--article-figure-width: 1040px;" id="float32-bit-layout">
  <a href="{{ 'assets/img/tinyjxllm/p2/float32-bit-layout.svg' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/float32-bit-layout.svg' | relative_url }}" width="1120" height="228" alt="The fp32 representation of 1.5, with one sign bit, eight exponent bits, and twenty-three stored fraction bits." loading="lazy">
  </a>
  <figcaption>Example of the bits in an fp32 value.</figcaption>
</figure>

The formats differ in their total number of bits and how they divide them between the exponent and mantissa:

| Format | Sign bits | Exponent bits | Fraction bits (mantissa) |
| ------ | --------- | ------------- | ------------------------ |
| fp32   | 1         | 8             | 23                       |
| fp16   | 1         | 5             | 10                       |
| bf16   | 1         | 8             | 7                        |

More exponent bits let us store larger and smaller numbers. More mantissa bits let us keep smaller differences between numbers, meaning more fine-grained values. Here is what happens when we store the same values in each format:

| Value we want | fp32                    | fp16       | bf16                    |
| ------------- | ----------------------- | ---------- | ----------------------- |
| `123.456`     | `123.45600128173828`    | `123.4375` | `123.5`                 |
| `123456`      | `123456.0`              | `inf`      | `123392.0`              |
| `1e-9`        | `9.999999717180685e-10` | `0.0`      | `9.968061931431293e-10` |

In fp16, `123456` becomes `inf` because it exceeds the largest finite value, `65504`: this is an **overflow**. At the other end, `1e-9` rounds to zero because it is smaller than the smallest positive value, about `5.96e-8`: this is an **underflow**. bf16 keeps both values finite and nonzero, but fp16 keeps more detail: in the first row, `123.4375` is closer to `123.456` than bf16's `123.5`.

The figure below compares matrix multiplication in each format. We tried to show some "failure modes" that can occur when using half-precision arrays:

<figure class="article-diagram" style="--article-figure-width: 1440px;" id="matmul-precision-comparison">
  <a href="{{ 'assets/img/tinyjxllm/p2/matmul-precision-comparison.svg' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/matmul-precision-comparison.svg' | relative_url }}" width="2702" height="980" alt="Four rows show two-by-two input matrices, the exact expected products, and results in fp32, fp16, and bf16: nearby values, large and small contributions, large products, and small products. All results are shown with their full Python float representations." loading="lazy">
  </a>
  <figcaption>Matmul in fp32, fp16, and bf16.</figcaption>
</figure>

### The training steps

We follow the approach from _Mixed Precision Training_.<d-cite key="micikevicius2018mixed"></d-cite> The overall steps are:

1. Keep a copy of the model weights in fp32. This is our **master copy**.
2. Create a lower-precision copy of the weights. We use this copy for the forward and backward passes (activations and gradients in fp16/bf16). We keep a few calculations in fp32, as explained below.
3. Use the gradients from the lower-precision computations to update the fp32 master weights. JAX returns the parameter gradients in fp32 because we differentiate with respect to the original fp32 model. At the next step, create a new lower-precision copy from those updated weights.

Updating the fp32 weights instead of lower-precision weights helps keep small updates that would disappear if applied directly to fp16 or bf16 weights, as we saw with the small contributions in the matmul examples.

Our model is already a pytree, so creating the lower-precision copy is straightforward. We use `jax.tree.map` to cast its arrays to the desired precision. That is what makes JAX pytrees very useful: if we didn't use pytrees, we would need to implement data type handling for each layer separately (i.e., update the `__call__` methods). We use the following function to change the precision of a model (`tree`) to a new data type (`dtype`):

```python
def cast_tree_to_type(tree, dtype):
    return jax.tree.map(
        lambda x: x.astype(dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x, tree
    )
```

The code below provides a simple translation of the aforementioned steps into JAX. We create a lower-precision version of the model inside the loss function to compute the activations (and gradients). However, we differentiate with respect to the original fp32 model:

```python
def loss_fn(model, x, y):
    compute_model = cast_tree_to_type(model, dtype=train_dtype)
    logits = compute_model(token_ids=x)
    return cross_entropy_loss(logits, y)

loss, grads = jax.value_and_grad(loss_fn)(model, x, y)
model, optim_state = optim_update(model=model, grad=grads, state=optim_state)
```

#### Loss scaling for fp16

Gradients are often small when training deep learning models. In fp16, some can round to zero during backpropagation, so they no longer affect the weight update. Keeping the master weights in fp32 cannot recover a gradient that has already become zero. We can reduce this problem using loss scaling: we multiply the loss by a constant `C`, which also multiplies its gradients by `C`, so fewer gradients become too small for fp16. After backpropagation, we divide the gradients by `C` in fp32 to restore their size before computing their norm, clipping them, or updating the weights. The following figure illustrates why we need loss scaling:

<figure class="article-diagram" style="--article-figure-width: 1440px;" id="loss-scaling-example">
  <a href="{{ 'assets/img/tinyjxllm/p2/loss-scaling.svg' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/loss-scaling.svg' | relative_url }}" width="2314" height="590" alt="Three illustrative rows add two small values: fp32 keeps a nonzero sum, fp16 without scaling gives zero, and fp16 with scaling keeps a nonzero sum that is converted to fp32 before division by the scale." loading="lazy">
  </a>
  <figcaption>Loss scaling in fp16.</figcaption>
</figure>

#### Calculations we keep in fp32

Loss scaling won't solve all mixed precision training issues, so we have to keep some computations in fp32. To do this, we identify operations where overflow or underflow may occur at lower precision. In general, we keep large sums, means, and softmax in fp32.

For example, in the RMSNorm layer, we cast the inputs to fp32 before squaring them because the squares may overflow in fp16. For the loss, we cast the logits before `logsumexp` and the final mean.

For attention, we replace our custom function with `jax.nn.dot_product_attention`. We do this for three reasons. First, as a built-in function, it is likely optimized. Second, it handles mixed precision internally. In particular, it uses fp32 accumulation for the query–key matmul and computes softmax in fp32. We can see this in the [JAX source](https://github.com/jax-ml/jax/blob/fc652f074d27bb48b2fce365acf2d12004985047/jax/_src/nn/functions.py#L958):

```python
logits_dtype = jnp.promote_types(query.dtype, np.float32)
logits = jnp_einsum.einsum(
    "BTNH,BSNH->BNTS", query, key,
    precision=precision, preferred_element_type=logits_dtype,
)
# Softmax is always carried out in fp32.
padded_logits = padded_logits.astype(np.float32)
probs = softmax(padded_logits, axis=-1).astype(key.dtype)
```

The third reason is that the built-in function gives us access to cuDNN's optimized attention through the `implementation="cudnn"` argument. We will see its benefits in the results below.

### Our implementation

In `training.py`, we add `--precision` to choose the training precision and `--scale` to choose the loss scale for fp16. We implement loss scaling and guard against fp16 overflow by skipping updates when the gradient norm is not finite. We also track the percentage of skipped updates.

<div class="article-comparison article-comparison--full" role="group" aria-label="Training code before and after mixed precision">
  <section class="article-code-pane" data-code-label="Before · training.py" aria-label="Training before mixed precision">
    {{ site.data.tinyjxllm_p2_mixed_precision.training_before | markdownify }}
  </section>
  <section class="article-code-pane" data-code-label="After · training.py" aria-label="Training after mixed precision">
    {{ site.data.tinyjxllm_p2_mixed_precision.training_after | markdownify }}
  </section>
</div>

In `transformer.py`, we mainly change RMSNorm to compute in fp32 and adjust the dimensions in multi-head attention to use `jax.nn.dot_product_attention`.

<div class="article-comparison article-comparison--full" role="group" aria-label="Transformer code before and after mixed precision">
  <section class="article-code-pane" data-code-label="Before · transformer.py" aria-label="Transformer before mixed precision">
    {{ site.data.tinyjxllm_p2_mixed_precision.transformer_before | markdownify }}
  </section>
  <section class="article-code-pane" data-code-label="After · transformer.py" aria-label="Transformer after mixed precision">
    {{ site.data.tinyjxllm_p2_mixed_precision.transformer_after | markdownify }}
  </section>
</div>

## Results

All runs use the same RTX 4090. Within each comparison, we keep the model and training settings the same.

### Loss comparison

We first compare the 22M-parameter model in fp32, fp16, and bf16. The final validation losses are almost the same:

| Precision | Validation loss |
| :-------- | --------------: |
| fp32      |          1.2945 |
| fp16      |          1.2953 |
| bf16      |          1.2952 |

<figure class="article-diagram" style="--article-figure-width: 691px;" id="precision-loss-results">
  <a href="{{ 'assets/img/tinyjxllm/p2/loss_curve_mp.png' | relative_url }}">
    <img src="{{ 'assets/img/tinyjxllm/p2/loss_curve_mp.png' | relative_url }}" width="691" height="379" alt="Validation loss curves for the 22M-parameter model in fp32, fp16, and bf16 nearly overlap." loading="lazy">
  </a>
  <figcaption>Validation loss for fp32, fp16, and bf16.</figcaption>
</figure>

Here, lowering precision has very little effect on the loss.

### Training time

For the 22M-parameter model, fp16 reduces the overall training time by **38%**, and bf16 by **28%**, compared with fp32.

| Precision | Overall time | Tokens/s |
| :-------- | -----------: | -------: |
| fp32      |      34m 46s |     307k |
| fp16      |      21m 28s |     495k |
| bf16      |      25m 02s |     412k |

Tokens/s is the median recorded training throughput between steps 34,000 and 40,000. Overall time is the logged run time.

We also compare fp32 and bf16 on the 95M-parameter model. The training time drops from **3h 39m to 2h 15m**, a **38%** reduction.

| Precision | Overall time | Tokens/s |
| :-------- | -----------: | -------: |
| fp32      |   3h 39m 04s |      89k |
| bf16      |   2h 14m 50s |     144k |

### cuDNN

Using `implementation="cudnn"` makes attention faster. Compared with the same precision without cuDNN, it reduces the overall training time by another **21–24%**.

| Model / precision | Without cuDNN | With cuDNN | Tokens/s, without → with |
| :---------------- | ------------: | ---------: | -----------------------: |
| 22M / fp16        |       21m 28s |    16m 53s |              495k → 611k |
| 22M / bf16        |       25m 02s |    19m 07s |              412k → 533k |
| 95M / bf16        |    2h 14m 50s | 1h 43m 11s |              144k → 185k |

For the 95M-parameter model, going from fp32 to bf16 with cuDNN brings training down from **3h 39m to 1h 43m**, saving **53%** of the time.

The runs are available in the [W&B project](https://forge.coreweave.com/wandb/andamamine-cleanmarl/JAX-LLMs-Blog).

### Generated examples

Here are two examples generated by our best model using greedy sampling.

**Prompt:**

> Tom and Jane are friends. One day, Jane goes to Tom’s house. Tom has a big pot of soup.

**Generated text:**

> He says, “Let’s have some soup!” Jane is very excited. She loves soup.
> Tom and Jane sit down at the table. Tom takes a spoon and starts to stir the soup. Jane watches him. She is very curious. “What are you doing?” she asks.
> Tom smiles. “I am stirring the soup. It’s so yummy!” he says. Jane is very excited. She loves soup too.
> Tom and Jane eat the soup together. They talk and laugh. They have a great time. They are very happy.

**Prompt:**

> Once upon a time, there was a beautiful cat.

**Generated text:**

> The cat had a big, soft bed. The cat loved to sleep on the bed every day.
> One day, the cat saw a little mouse. The mouse was very small and cute. The cat wanted to play with the mouse. The cat said, "Mouse, let's play together!" The mouse was scared, but the cat was nice.
> The cat and the mouse played all day. They had so much fun. When they were tired, they both lay down on the big, soft bed. The cat and the mouse became best friends. They played together every day and slept on the bed together.

## What is next?

Next, we will focus on training bigger models using bigger datasets. So far, we have only tested models with fewer than 100M parameters, trained on TinyStories.

To do this, we will work on sharding and training our model across many GPUs.
