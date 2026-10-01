mod decisions;
mod laya;
mod server;
mod ui;

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    server::run().await
}
