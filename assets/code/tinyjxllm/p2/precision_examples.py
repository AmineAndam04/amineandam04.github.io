"""Small numerical examples for the mixed-precision section of Part 2."""

import jax
import jax.numpy as jnp
import jaxlib


def show(label, value):
    print(f"  {label}: {float(value):.10g} (dtype={value.dtype})")


def main():
    print(f"JAX: {jax.__version__}; jaxlib: {jaxlib.__version__}")
    print(f"Devices: {jax.devices()}")
    formats = (("FP32", jnp.float32), ("FP16", jnp.float16), ("BF16", jnp.bfloat16))

    print("\n1. Range and rounding")
    for name, dtype in formats:
        info = jnp.finfo(dtype)
        print(f"\n{name}")
        print(f"  largest finite value: {float(info.max):.10g}")
        print(f"  smallest positive normal: {float(info.tiny):.10g}")
        for number in (652220.0, 1.001, 1e-8):
            show(f"array({number})", jnp.array(number, dtype=dtype))

    print("\n2. Adding a small value to a larger one")
    for name, dtype in formats:
        print(f"\n{name}")
        for number in (256.0, 2048.0):
            value = jnp.array(number, dtype=dtype)
            show(f"{number:g} + 1", value + jnp.array(1.0, dtype=dtype))
            show(f"next value after {number:g}", jnp.nextafter(value, jnp.array(jnp.inf, dtype=dtype)))
        show("2048 + 2", jnp.array(2048.0, dtype=dtype) + jnp.array(2.0, dtype=dtype))
        show("1 - 0.0001", jnp.array(1.0, dtype=dtype) - jnp.array(0.0001, dtype=dtype))

    print("\n3. Sequential addition versus JAX's sum (4096 ones)")
    for name, dtype in formats:
        print(f"\n{name}")
        one = jnp.array(1.0, dtype=dtype)
        sequential = jax.lax.fori_loop(
            0, 4096, lambda _, total: total + one, jnp.array(0.0, dtype=dtype)
        )
        values = jnp.ones(4096, dtype=dtype)
        show("sequential addition in this dtype", sequential)
        show("jnp.sum, default dtype", jnp.sum(values))
        show("jnp.sum, float32 output", jnp.sum(values, dtype=jnp.float32))

    print("\n4. Cast before squaring")
    values = jnp.array([300.0, 300.0], dtype=jnp.float16)
    show("square in float16, then mean in float32", jnp.mean(values**2, dtype=jnp.float32))
    show("cast to float32, then square and mean", jnp.mean(values.astype(jnp.float32) ** 2))

    print("\n5. A float32 accumulator can still have a float16 output")
    values = jnp.ones(70000, dtype=jnp.float16)
    show("jnp.sum, default output", jnp.sum(values))
    show("jnp.sum, float32 output", jnp.sum(values, dtype=jnp.float32))

    print("\n6. Loss scaling through a low-precision cast")

    def scaled_loss(weight, scale):
        low_precision_weight = weight.astype(jnp.float16)
        loss = low_precision_weight.astype(jnp.float32) * jnp.array(1e-8, dtype=jnp.float32)
        return scale * loss

    weight = jnp.array(1.0, dtype=jnp.float32)
    for scale in (1.0, 32768.0):
        gradient = jax.grad(scaled_loss)(weight, jnp.array(scale, dtype=jnp.float32))
        show(f"gradient after unscaling, scale={scale:g}", gradient / scale)


if __name__ == "__main__":
    main()
