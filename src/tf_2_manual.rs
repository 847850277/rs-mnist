// A small translation of the TensorFlow `tf_2_manual.py` example into Rust using ndarray.
// It demonstrates constants, placeholder-like function inputs, addition, a linear model y = W*x + b,
// variable initialization and assignment.

use ndarray::{Array1, ArrayD, Ix1, arr0, arr1};

pub fn run_tf_2_manual() {
    // Constants (scalars)
    let node1 = arr0(3.0f32);
    let node2 = arr0(4.0f32);
    let node3 = node1 + node2;

    tracing::info!("node3: {:?}", node3);
    tracing::info!("node3 value: {}", node3[()]);

    // "Placeholders" are just function arguments in Rust; here we'll emulate using local variables.
    let a = arr1(&[3.0f32]);
    let b = arr1(&[4.5f32]);
    let adder_node = &a + &b;
    tracing::info!("adder_node: {:?}", adder_node);

    let a_vec = arr1(&[1.0f32, 3.0]);
    let b_vec = arr1(&[2.0f32, 4.0]);
    let adder_node2 = &a_vec + &b_vec;
    tracing::info!("adder_node2: {:?}", adder_node2);

    // Linear model: W * x + b
    // We'll use 1-D arrays where W and b are scalars for simplicity (like the Python example).
    let mut w = arr0(0.3f32); // Variable W
    let mut bb = arr0(-0.3f32); // Variable b

    let x = arr1(&[1.0f32, 2.0, 3.0, 4.0]);

    // linear_model = W * x + b  -> broadcast scalar over vector
    let linear_model = x.mapv(|v| w[()] * v + bb[()]);
    tracing::info!("linear_model: {:?}", linear_model);

    // Assign new values to W and b (like tf.assign)
    w[()] = -1.0;
    bb[()] = 1.0;

    let linear_model2 = x.mapv(|v| w[()] * v + bb[()]);
    tracing::info!("linear_model after assign: {:?}", linear_model2);
}
