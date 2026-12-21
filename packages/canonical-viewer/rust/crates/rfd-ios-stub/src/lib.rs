//! Passthrough to crates.io `rfd` on desktop/web and minimal no-op stub on iOS.

#[cfg(not(target_os = "ios"))]
pub use rfd::*;

#[cfg(target_os = "ios")]
#[expect(clippy::unused_self)]
mod ios_stub {
    use std::path::PathBuf;

    /// Stub for `rfd::FileDialog` on iOS.
    #[derive(Debug, Default)]
    pub struct FileDialog;

    impl FileDialog {
        /// Creates a new stub file dialog.
        pub fn new() -> Self {
            Self
        }

        /// Ignores the suggested file name.
        pub fn set_file_name(self, _file_name: impl Into<String>) -> Self {
            self
        }

        /// Ignores the dialog title.
        pub fn set_title(self, _title: impl Into<String>) -> Self {
            self
        }

        /// Ignores a file extension filter.
        pub fn add_filter(self, _name: impl Into<String>, _extensions: &[impl ToString]) -> Self {
            self
        }

        /// Always returns `None` on iOS.
        pub fn save_file(self) -> Option<PathBuf> {
            None
        }

        /// Always returns `None` on iOS.
        pub fn pick_file(self) -> Option<PathBuf> {
            None
        }

        /// Always returns `None` on iOS.
        pub fn pick_files(self) -> Option<Vec<PathBuf>> {
            None
        }

        /// Always returns `None` on iOS.
        pub fn pick_folder(self) -> Option<PathBuf> {
            None
        }
    }

    /// Stub for `rfd::MessageLevel` on iOS.
    #[derive(Debug, Clone, Copy, Default)]
    pub enum MessageLevel {
        /// Informational message.
        #[default]
        Info,
        /// Warning message.
        Warning,
        /// Error message.
        Error,
    }

    /// Stub for `rfd::MessageDialog` on iOS.
    #[derive(Debug, Default)]
    pub struct MessageDialog;

    impl MessageDialog {
        /// Creates a new stub message dialog.
        pub fn new() -> Self {
            Self
        }

        /// Ignores the message level.
        pub fn set_level(self, _level: MessageLevel) -> Self {
            self
        }

        /// Ignores the dialog title.
        pub fn set_title(self, _title: impl Into<String>) -> Self {
            self
        }

        /// Ignores the dialog description.
        pub fn set_description(self, _desc: impl Into<String>) -> Self {
            self
        }

        /// No-op on iOS.
        pub fn show(self) {}
    }
}

#[cfg(target_os = "ios")]
pub use ios_stub::*;
