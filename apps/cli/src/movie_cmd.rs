// SPDX-License-Identifier: MIT
//! Bidirectional `.wmov` <-> `.wmov.jsonl` converter (`wasmulator movie <export|import>`).

use std::fs;
use std::path::Path;

use wasmulator_runtime_common::{export_jsonl, import_jsonl, WmovMovie};

use crate::cli::{MovieAction, MovieArgs};
use crate::error::CliError;

/// Summary of a completed `wasmulator movie` conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovieConvertSummary {
    pub action: MovieAction,
    pub system: String,
    pub total_frames: u64,
    pub rle_runs: usize,
    pub has_initial_state: bool,
    pub output_bytes: usize,
}

/// Executes `wasmulator movie <export|import> <input> <output>`.
pub fn execute_movie(args: &MovieArgs) -> Result<MovieConvertSummary, CliError> {
    convert_movie(args.action, &args.input, &args.output)
}

/// Performs `.wmov` <-> `.wmov.jsonl` conversion between `input` and `output`.
pub fn convert_movie(
    action: MovieAction,
    input: &Path,
    output: &Path,
) -> Result<MovieConvertSummary, CliError> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    match action {
        MovieAction::Export => {
            let bin = fs::read(input)?;
            let movie = WmovMovie::decode(&bin)?;
            let jsonl = export_jsonl(&movie)?;
            fs::write(output, &jsonl)?;
            Ok(MovieConvertSummary {
                action,
                system: movie.header.system_id.as_str().to_string(),
                total_frames: movie.total_frames(),
                rle_runs: movie.runs.len(),
                has_initial_state: movie.initial_state.is_some(),
                output_bytes: jsonl.len(),
            })
        }
        MovieAction::Import => {
            let text = fs::read_to_string(input)?;
            let movie = import_jsonl(&text)?;
            let bin = movie.encode()?;
            fs::write(output, &bin)?;
            Ok(MovieConvertSummary {
                action,
                system: movie.header.system_id.as_str().to_string(),
                total_frames: movie.total_frames(),
                rle_runs: movie.runs.len(),
                has_initial_state: movie.initial_state.is_some(),
                output_bytes: bin.len(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::{button_bits, InputFrame, SystemId};

    #[test]
    fn movie_export_import_round_trip() {
        let tmp =
            std::env::temp_dir().join(format!("wasmulator-movie-test-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let wmov_in = tmp.join("sample.wmov");
        let jsonl_mid = tmp.join("sample.wmov.jsonl");
        let wmov_out = tmp.join("roundtrip.wmov");

        let mut movie = WmovMovie::new(SystemId::Nes, [0x55u8; 32]);
        movie.push_run(30, InputFrame::neutral());
        let mut press = InputFrame::neutral();
        press.pad_buttons[0] = button_bits::A | button_bits::START;
        movie.push_run(10, press);
        let original_bin = movie.encode().unwrap();
        fs::write(&wmov_in, &original_bin).unwrap();

        let exp = convert_movie(MovieAction::Export, &wmov_in, &jsonl_mid).unwrap();
        assert_eq!(exp.total_frames, 40);
        assert_eq!(exp.rle_runs, 2);

        let imp = convert_movie(MovieAction::Import, &jsonl_mid, &wmov_out).unwrap();
        assert_eq!(imp.total_frames, 40);
        assert_eq!(imp.rle_runs, 2);

        let final_bin = fs::read(&wmov_out).unwrap();
        assert_eq!(final_bin, original_bin);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn movie_psp_analog_axes_round_trip() {
        let tmp =
            std::env::temp_dir().join(format!("wasmulator-movie-psp-test-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let wmov_in = tmp.join("psp_analog.wmov");
        let jsonl_mid = tmp.join("psp_analog.wmov.jsonl");
        let wmov_out = tmp.join("psp_analog_rt.wmov");

        let mut movie = WmovMovie::new(SystemId::Psp, [0x77u8; 32]);
        movie.push_run(10, InputFrame::neutral());
        let mut steer = InputFrame::neutral();
        steer.pad_buttons[0] = button_bits::A | button_bits::L | button_bits::HOME;
        steer.pad_axes[0] = [24_000, -16_000, 0, 0, 0, 0];
        movie.push_run(15, steer);
        let original_bin = movie.encode().unwrap();
        fs::write(&wmov_in, &original_bin).unwrap();

        let exp = convert_movie(MovieAction::Export, &wmov_in, &jsonl_mid).unwrap();
        assert_eq!(exp.system, "psp");
        assert_eq!(exp.total_frames, 25);
        let jsonl_text = fs::read_to_string(&jsonl_mid).unwrap();
        assert!(jsonl_text.contains("24000"));
        assert!(jsonl_text.contains("-16000"));

        let imp = convert_movie(MovieAction::Import, &jsonl_mid, &wmov_out).unwrap();
        assert_eq!(imp.system, "psp");
        assert_eq!(imp.total_frames, 25);
        assert_eq!(fs::read(&wmov_out).unwrap(), original_bin);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn movie_pc88_keyboard_joypad_mouse_round_trip() {
        use wasmulator_core_api::pointer_flags;

        let tmp =
            std::env::temp_dir().join(format!("wasmulator-movie-pc88-test-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let wmov_in = tmp.join("pc88_input.wmov");
        let jsonl_mid = tmp.join("pc88_input.wmov.jsonl");
        let wmov_out = tmp.join("pc88_input_rt.wmov");

        let mut movie = WmovMovie::new(SystemId::Pc88, [0x88u8; 32]);
        movie.push_run(10, InputFrame::neutral());
        let mut frame = InputFrame::neutral();
        frame.pad_buttons[0] = button_bits::UP | button_bits::A | button_bits::B;
        frame.set_matrix_key(2, 1, true); // PC-88 'A' (Row 2 Col 1)
        frame.set_matrix_key(9, 6, true); // PC-88 SPACE (Row 9 Col 6)
        frame.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        frame.pointer_x = 12;
        frame.pointer_y = -6;
        frame.pointer_buttons = 1;
        movie.push_run(15, frame);
        let original_bin = movie.encode().unwrap();
        fs::write(&wmov_in, &original_bin).unwrap();

        let exp = convert_movie(MovieAction::Export, &wmov_in, &jsonl_mid).unwrap();
        assert_eq!(exp.system, "pc88");
        assert_eq!(exp.total_frames, 25);

        let imp = convert_movie(MovieAction::Import, &jsonl_mid, &wmov_out).unwrap();
        assert_eq!(imp.system, "pc88");
        assert_eq!(imp.total_frames, 25);
        assert_eq!(fs::read(&wmov_out).unwrap(), original_bin);

        let _ = fs::remove_dir_all(&tmp);
    }
}
