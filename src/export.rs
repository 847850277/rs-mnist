use burn::{
    prelude::*,
    record::{CompactRecorder, NamedMpkFileRecorder, Recorder},
};

use crate::model::{Model, ModelConfig};

/// 将训练好的模型权重导出为 NamedMpk 格式
/// （每个参数一个 .mpk 文件，Python 可用 msgpack 读取）
pub fn export_weights(
    model_path: &str,   // artifacts/model（不含后缀）
    output_dir: &str,   // 导出目标目录
) {
    type B = burn::backend::NdArray<f32>;
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    // 1. 从 CompactRecorder 加载训练模型
    let record = CompactRecorder::new()
        .load(model_path.into(), &device)
        .expect("无法加载模型，请先运行 cargo run --release 训练");

    let model: Model<B> = ModelConfig::new(10).init(&device).load_record(record);

    // 2. 用 NamedMpkFileRecorder 导出（每层参数为独立文件）
    std::fs::create_dir_all(output_dir).expect("无法创建导出目录");
    NamedMpkFileRecorder::<burn::record::FullPrecisionSettings>::new()
        .record(model.into_record(), output_dir.into())
        .expect("权重导出失败");

    println!("✅ 权重已导出到：{output_dir}/");
    println!("   下一步：运行 python3 convert_to_onnx.py");
}
