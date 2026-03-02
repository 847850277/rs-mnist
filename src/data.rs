use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::vision::MnistItem,
    },
    prelude::*,
};

/// 将 MnistItem 批次化为 Tensor
#[derive(Clone, Debug)]
pub struct MnistBatcher<B: Backend> {
    device: B::Device,
}

impl<B: Backend> MnistBatcher<B> {
    pub fn new(device: B::Device) -> Self {
        Self { device }
    }
}

/// 批次数据结构
#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    /// shape: [N, 1, 28, 28]
    pub images: Tensor<B, 4>,
    pub targets: Tensor<B, 1, Int>,
}

impl<B: Backend> Batcher<MnistItem, MnistBatch<B>> for MnistBatcher<B> {
    fn batch(&self, items: Vec<MnistItem>) -> MnistBatch<B> {
        let images = items
            .iter()
            .map(|item| {
                // 将 [[f32;28];28] 展平成 784 个像素，归一化到 [0, 1]
                let pixels: Vec<f32> = item.image.iter()
                    .flatten()
                    .map(|&p| p / 255.0)
                    .collect();
                // shape [1, 1, 28, 28]
                let data = TensorData::new(pixels, [1, 1, 28, 28]);
                Tensor::<B, 4>::from_data(data.convert::<B::FloatElem>(), &self.device)
            })
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data(
                    TensorData::from([(item.label as i64)]),
                    &self.device,
                )
            })
            .collect();

        // [N, 1, 28, 28]
        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        MnistBatch { images, targets }
    }
}
