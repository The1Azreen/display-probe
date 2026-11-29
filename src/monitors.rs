//! Connected monitors, in the order winit lists them (Windows'
//! EnumDisplayMonitors order), so an index here can be passed to
//! `egui::ViewportBuilder::with_monitor`.

#[derive(Clone, Debug, PartialEq)]
pub struct Monitor {
    /// Position in winit's `available_monitors()`.
    pub index: usize,
    /// "Display 2" (from the device name \\.\DISPLAY2).
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub primary: bool,
}

impl Monitor {
    pub fn label(&self) -> String {
        format!("{} · {}×{}{}", self.name, self.width, self.height, if self.primary { " · primary" } else { "" })
    }
}

#[cfg(windows)]
pub fn list() -> Vec<Monitor> {
    use windows_sys::Win32::Foundation::{LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW,
    };
    use windows_sys::core::BOOL;

    unsafe extern "system" fn collect(monitor: HMONITOR, _: HDC, _: *mut RECT, data: LPARAM) -> BOOL {
        // SAFETY: `data` is the &mut Vec passed to EnumDisplayMonitors below, alive for the call.
        let out = unsafe { &mut *(data as *mut Vec<Monitor>) };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: `info` is a MONITORINFOEXW with cbSize set, as GetMonitorInfoW requires.
        if unsafe { GetMonitorInfoW(monitor, &mut info as *mut MONITORINFOEXW as *mut MONITORINFO) } != 0 {
            let r = info.monitorInfo.rcMonitor;
            let len = info.szDevice.iter().position(|&c| c == 0).unwrap_or(info.szDevice.len());
            let device = String::from_utf16_lossy(&info.szDevice[..len]);
            let number = device.trim_start_matches(r"\\.\DISPLAY");
            let name = if number.chars().all(|c| c.is_ascii_digit()) && !number.is_empty() {
                format!("Display {number}")
            } else {
                device
            };
            out.push(Monitor {
                index: out.len(),
                name,
                width: (r.right - r.left).max(0) as u32,
                height: (r.bottom - r.top).max(0) as u32,
                primary: info.monitorInfo.dwFlags & 1 != 0,
            });
        }
        1
    }

    let mut out: Vec<Monitor> = Vec::new();
    // SAFETY: the callback only runs during this call and only touches `out`.
    unsafe {
        EnumDisplayMonitors(
            std::ptr::null_mut(),
            std::ptr::null(),
            Some(collect),
            &mut out as *mut Vec<Monitor> as LPARAM,
        );
    }
    out
}

#[cfg(not(windows))]
pub fn list() -> Vec<Monitor> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    #[test]
    fn lists_at_least_one_monitor() {
        let monitors = super::list();
        assert!(!monitors.is_empty());
        assert_eq!(monitors.iter().filter(|m| m.primary).count(), 1, "{monitors:?}");
        for (i, m) in monitors.iter().enumerate() {
            assert_eq!(m.index, i);
            assert!(m.width > 0 && m.height > 0);
        }
    }
}
