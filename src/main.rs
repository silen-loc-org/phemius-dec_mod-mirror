use std::process::ExitCode;

use local_decisions::{config::Config, engine::Engine, server};

#[actix_web::main]
async fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let config = match Config::from_env() {
        Ok(config) => config,
        Err(error) => {
            eprintln!("configuration error: {error}");
            return ExitCode::FAILURE;
        }
    };
    log::info!("loading {}", config.model_label());

    let engine = match Engine::load(&config).await {
        Ok(engine) => engine,
        Err(error) => {
            log::error!("cannot load the model: {error}");
            return ExitCode::FAILURE;
        }
    };

    match server::run(&config, engine).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!("server stopped: {error}");
            ExitCode::FAILURE
        }
    }
}
