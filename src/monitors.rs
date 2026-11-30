//! Connected monitors, in the order winit lists them (Windows'
//! EnumDisplayMonitors order), so an index here can be passed to
//! `egui::ViewportBuilder::with_monitor`.

#[derive(Clone, Debug, PartialEq)]
pub struct Monitor {
    /// Position in winit's `available_monitors()`.
    pub index: usize,
    /// "Display 2" (from the device name \\.\DISPLAY2).
    pub name: String,
    /// GDI device name, `\\.\DISPLAY2`.
    pub device: String,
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
                device.clone()
            };
            out.push(Monitor {
                index: out.len(),
                name,
                device,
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

/// GDI names (`\\.\DISPLAY1`) of the displays that have Windows HDR turned on.
#[cfg(windows)]
pub fn hdr_displays() -> Vec<String> {
    use windows_sys::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
        DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO, DISPLAYCONFIG_MODE_INFO,
        DISPLAYCONFIG_PATH_INFO, DISPLAYCONFIG_SOURCE_DEVICE_NAME, DisplayConfigGetDeviceInfo,
        GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS, QueryDisplayConfig,
    };
    let (mut np, mut nm) = (0u32, 0u32);
    // SAFETY: plain out-parameters, then arrays of the sizes Windows asked for.
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != 0 {
            return Vec::new();
        }
        let mut paths: Vec<DISPLAYCONFIG_PATH_INFO> = vec![std::mem::zeroed(); np as usize];
        let mut modes: Vec<DISPLAYCONFIG_MODE_INFO> = vec![std::mem::zeroed(); nm as usize];
        if QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut np,
            paths.as_mut_ptr(),
            &mut nm,
            modes.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return Vec::new();
        }
        let header = |kind, size: usize, adapter, id| DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: kind,
            size: size as u32,
            adapterId: adapter,
            id,
        };
        let mut out = Vec::new();
        for p in &paths[..np as usize] {
            let mut colour: DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO = std::mem::zeroed();
            colour.header = header(
                DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
                std::mem::size_of_val(&colour),
                p.targetInfo.adapterId,
                p.targetInfo.id,
            );
            // Bit 1 of the flags: advanced colour (HDR) enabled.
            if DisplayConfigGetDeviceInfo(&mut colour.header) != 0 || colour.Anonymous.value & 2 == 0 {
                continue;
            }
            let mut source: DISPLAYCONFIG_SOURCE_DEVICE_NAME = std::mem::zeroed();
            source.header = header(
                DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                std::mem::size_of_val(&source),
                p.sourceInfo.adapterId,
                p.sourceInfo.id,
            );
            if DisplayConfigGetDeviceInfo(&mut source.header) == 0 {
                let name = &source.viewGdiDeviceName;
                let len = name.iter().position(|&c| c == 0).unwrap_or(name.len());
                out.push(String::from_utf16_lossy(&name[..len]));
            }
        }
        out
    }
}

#[cfg(not(windows))]
pub fn hdr_displays() -> Vec<String> {
    Vec::new()
}

/// GDI name of the display containing (or nearest to) a point in physical pixels.
#[cfg(windows)]
pub fn device_at(x: i32, y: i32) -> Option<String> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromPoint,
    };
    // SAFETY: MonitorFromPoint takes a value; GetMonitorInfoW gets a sized MONITORINFOEXW.
    unsafe {
        let monitor = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        if GetMonitorInfoW(monitor, &mut info as *mut MONITORINFOEXW as *mut MONITORINFO) == 0 {
            return None;
        }
        let len = info.szDevice.iter().position(|&c| c == 0).unwrap_or(info.szDevice.len());
        Some(String::from_utf16_lossy(&info.szDevice[..len]))
    }
}

#[cfg(not(windows))]
pub fn device_at(_x: i32, _y: i32) -> Option<String> {
    None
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
        // HDR displays are among the connected ones, and the primary's origin is on one.
        let devices: Vec<_> = monitors.iter().map(|m| m.device.clone()).collect();
        for d in super::hdr_displays() {
            assert!(devices.contains(&d), "{d} not in {devices:?}");
        }
        assert!(super::device_at(0, 0).is_some_and(|d| devices.contains(&d)));
    }
}
