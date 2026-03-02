mod data;
mod export;
mod infer;
mod infer_v2;
mod model;
mod training;

use burn::backend::{Autodiff, NdArray};
use burn::optim::AdamConfig;

use model::ModelConfig;
use training::{train, TrainingConfig};

type MyBackend = NdArray<f32>;
type MyAutodiffBackend = Autodiff<MyBackend>;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("train");

    match command {
        "infer" => {
            let image_path = args.get(2).map(String::as_str).unwrap_or("9.png");
            infer::infer("artifacts/model", image_path);
        }
        "infer_v2" => {
            let image_path = args.get(2).map(String::as_str).unwrap_or("9.png");
            infer_v2::infer_v2("artifacts/mnist.onnx", image_path);
        }
        "export" => {
            export::export_weights("artifacts/model", "artifacts/weights");
        }
        _ => {
            let device = burn::backend::ndarray::NdArrayDevice::Cpu;
            let config = TrainingConfig::new(ModelConfig::new(10), AdamConfig::new());
            train::<MyAutodiffBackend>("artifacts", config, device);
        }
    }
}
