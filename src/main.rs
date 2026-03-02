mod tf_2_manual;

fn main() {

    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer() // 在测试中输出
        .try_init();

    tf_2_manual::run_tf_2_manual();
}
