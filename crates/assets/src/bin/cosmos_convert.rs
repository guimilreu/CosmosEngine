//! Converte os modelos e movimentos de origem para o formato do jogo.
//!
//! `cosmos_convert <receita> <pasta das fontes> <pasta de saída> [nome]`
//! `cosmos_convert creditos <pasta>` lista a autoria do que há nos arquivos prontos.

use cosmos_assets::convert::{ConvertError, recipe::Recipe};
use std::{path::Path, process::ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [mode, folder] = &args[..]
        && mode == "creditos"
    {
        return match cosmos_assets::credits(Path::new(folder)) {
            Ok(credits) => {
                credits.iter().for_each(|credit| println!("- {credit}"));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("erro: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let [recipe, sources, output, only @ ..] = &args[..] else {
        eprintln!("uso: cosmos_convert <receita> <pasta das fontes> <pasta de saída> [nome]");
        return ExitCode::FAILURE;
    };
    match run(recipe, sources, output, only.first()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("erro: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(
    recipe: &str,
    sources: &str,
    output: &str,
    only: Option<&String>,
) -> Result<(), ConvertError> {
    let recipe = Recipe::parse(&std::fs::read_to_string(recipe)?)?;
    let mut built = 0;
    for item in &recipe.items {
        if only.is_none_or(|only| only == item.name()) {
            let report = recipe.build(item, Path::new(sources), Path::new(output));
            println!(
                "{}",
                report.map_err(|e| { ConvertError::new(format!("{}: {e}", item.name())) })?
            );
            built += 1;
        }
    }
    if built == 0 {
        return Err(ConvertError::new("nada na receita com esse nome"));
    }
    Ok(())
}
