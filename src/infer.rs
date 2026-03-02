use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder},
};
use image::{imageops::FilterType, GenericImageView};

use crate::model::{Model, ModelConfig};

type B = burn::backend::NdArray<f32>;

/// 加载 PNG → 灰度 → 28x28 → Tensor[1,1,28,28]
fn load_image(path: &str) -> Tensor<B, 4> {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    let img = image::open(path).unwrap_or_else(|e| panic!("无法打开图片 {path}: {e}"));

    // 转灰度并缩放到 28x28
    let gray = img.grayscale();
    let resized = gray.resize_exact(28, 28, FilterType::Lanczos3);

    // 收集像素，MNIST 格式为白字黑底（值越大越亮），
    // 普通手写图片通常是黑字白底，需要反色
    let pixels: Vec<f32> = resized
        .pixels()
        .map(|(_, _, p)| {
            let luma = p[0] as f32 / 255.0;
            1.0 - luma // 反色：黑字白底 → 白字黑底
        })
        .collect();

    let data = TensorData::new(pixels, [1, 1, 28, 28]);
    Tensor::<B, 4>::from_data(data, &device)
}

/// 推理入口
pub fn infer(model_path: &str, image_path: &str) {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    println!("加载模型：{model_path}");
    let record = CompactRecorder::new()
        .load(model_path.into(), &device)
        .unwrap_or_else(|e| panic!("无法加载模型：{e}\n请先运行 cargo run --release"));
    let model: Model<B> = ModelConfig::new(10).init(&device).load_record(record);

    println!("加载图片：{image_path}");
    let input = load_image(image_path);

    // 前向推理
    let logits = model.forward(input); // [1, 10]
    let probs = burn::tensor::activation::softmax(logits.clone(), 1); // [1, 10]

    let logits_data = logits.into_data();
    let probs_data = probs.into_data();

    let logits_vals: Vec<f32> = logits_data.convert::<f32>().to_vec().unwrap();
    let probs_vals: Vec<f32>  = probs_data.convert::<f32>().to_vec().unwrap();

    // argmax
    let (pred, confidence) = probs_vals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, &p)| (i, p))
        .unwrap();

    println!("\n── 推理结果 ─────────────────────────────");
    println!("  预测数字：{pred}  (置信度 {:.1}%)", confidence * 100.0);
    println!("\n── 各类别概率 ──────────────────────────");
    for (digit, (prob, logit)) in probs_vals.iter().zip(logits_vals.iter()).enumerate() {
        let bar: String = "#".repeat((prob * 40.0) as usize);
        let marker = if digit == pred { " ←" } else { "" };
        println!("  {digit}: {bar:<40} {:.1}%  (logit {logit:+.3}){marker}", prob * 100.0);
    }
}
