//! The fpsprobe look: egui's stock dark theme, fpsprobe's highlight colours and
//! Fjalla One (SIL OFL 1.1, assets/fonts/OFL.txt) for headings and big numbers.

use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, FontId, TextStyle};
use std::sync::Arc;

pub const ORANGE: Color32 = Color32::from_rgb(255, 170, 60);
pub const BLUE: Color32 = Color32::from_rgb(90, 170, 255);
pub const GREEN: Color32 = Color32::from_rgb(110, 210, 120);
pub const YELLOW: Color32 = Color32::from_rgb(230, 190, 80);
pub const RED: Color32 = Color32::from_rgb(230, 110, 110);

const FJALLA: &[u8] = include_bytes!("../assets/fonts/FjallaOne-Regular.ttf");

pub fn display_font() -> FontFamily {
    FontFamily::Name("fjalla".into())
}

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert("fjalla".into(), Arc::new(FontData::from_static(FJALLA)));
    // Fjalla One first, then egui's default fonts for any glyph it lacks.
    let mut chain = vec!["fjalla".to_string()];
    chain.extend(fonts.families[&FontFamily::Proportional].iter().cloned());
    fonts.families.insert(display_font(), chain);
    ctx.set_fonts(fonts);
    ctx.all_styles_mut(|style| {
        style.text_styles.insert(TextStyle::Heading, FontId::new(22.0, display_font()));
    });
}
