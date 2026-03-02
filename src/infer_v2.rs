use image::{imageops::FilterType, GenericImageView};
use ort::{inputs, session::Session, value::Tensor};

/// 加载图片 → 灰度 → 28x28 → ndarray [1,1,28,28] f32
fn load_image(path: &str) -> ndarray::Array4<f32> {
    let img = image::open(path).unwrap_or_else(|e| panic!("无法打开图片 {path}: {e}"));

    let gray = img.grayscale();
    let resized = gray.resize_exact(28, 28, FilterType::Lanczos3);

    let mut arr = ndarray::Array4::<f32>::zeros([1, 1, 28, 28]);
    for (x, y, p) in resized.pixels() {
        let luma = p[0] as f32 / 255.0;
        arr[[0, 0, y as usize, x as usize]] = 1.0 - luma; // 反色：黑字白底 → 白字黑底
    }
    arr
}

/// softmax over last dim
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|&e| e / sum).collect()
}

/// ONNX 推理入口
pub fn infer_v2(onnx_path: &str, image_path: &str) {
    println!("加载 ONNX 模型：{onnx_path}");
    let mut session = Session::builder()
        .expect("ONNX Runtime 初始化失败")
        .commit_from_file(onnx_path)
        .unwrap_or_else(|e| panic!("无法加载 ONNX 模型：{e}\n请先运行 python3 convert_to_onnx.py"));

    println!("加载图片：{image_path}");
    let arr = load_image(image_path);

    // ort 2.x: 先从 ndarray 构建 Tensor Value，再传引用给 session
    let tensor = Tensor::<f32>::from_array(arr).expect("构建输入 Tensor 失败");

    let outputs = session
        .run(inputs!["image" => &tensor])
        .expect("推理失败");

    // ort 2.x: try_extract_tensor 返回 (Shape, &[ElementType])
    let (_, logits_raw) = outputs["logits"]
        .try_extract_tensor::<f32>()
        .expect("提取输出失败");
    let logits: Vec<f32> = logits_raw.to_vec();

    let probs = softmax(&logits);

    let (pred, confidence) = probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, &p)| (i, p))
        .unwrap();

    println!("\n── 推理结果 (ONNX Runtime) ──────────────");
    println!("  预测数字：{pred}  (置信度 {:.1}%)", confidence * 100.0);
    println!("\n── 各类别概率 ──────────────────────────");
    for (digit, (&prob, &logit)) in probs.iter().zip(logits.iter()).enumerate() {
        let bar: String = "#".repeat((prob * 40.0) as usize);
        let marker = if digit == pred { " ←" } else { "" };
        println!("  {digit}: {bar:<40} {:.1}%  (logit {logit:+.3}){marker}", prob * 100.0);
    }
}
