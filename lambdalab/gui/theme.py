"""Colour themes: restrained dark instrument theme and a light print theme (no glow, no blur)."""

DARK = {
    "name": "dark",
    "bg": "#0b121c", "card": "#121e2d", "panel": "#101a27", "panel2": "#152234", "border": "#24344a",
    "text": "#d3deea", "muted": "#8396ad", "accent": "#22d3ee",
    "rim": "#9fb2c8", "grid": "#2a3b52", "grid_label": "#7b8ca3", "angle_label": "#5f7189",
    "ring": "#b8862b", "ring_label": "#d9a441",
    "traj": "#ff3ea5", "alt": "#2ee6a0", "contrast": "#29d3f0", "spec": "#5aa9ff",
    "ceiling": "#a98bff", "reach": "#ffb43a", "faint_traj": "#6a2d4f", "faint_ceiling": "#3b3466", "device": "#eef3ff",
    "ok": "#2ee6a0", "bad": "#ff5470", "warn": "#ffb43a",
    "ruler": {"vswr": "#5aa9ff", "loss": "#2ee6a0", "l360": "#ffb43a", "d0": "#a98bff", "d": "#a98bff",
              "K": "#5aa9ff", "kappa": "#2ee6a0", "rc": "#ff5470", "ml": "#ffb43a"},
    "grey": "#3a4a60",
}

LIGHT = {
    "name": "light",
    "bg": "#ffffff", "card": "#ffffff", "panel": "#f4f6f9", "panel2": "#e9edf2", "border": "#c9d1db",
    "text": "#1b2430", "muted": "#5d6b7c", "accent": "#0b7fa5",
    "rim": "#1b2430", "grid": "#a7b0bb", "grid_label": "#303a46", "angle_label": "#6a7685",
    "ring": "#d38b14", "ring_label": "#b87504",
    "traj": "#f0247f", "alt": "#00b45a", "contrast": "#0aa5c8", "spec": "#1a7fe0",
    "ceiling": "#7c4dff", "reach": "#d98200", "faint_traj": "#f7b3d1", "faint_ceiling": "#9ec9ff", "device": "#1d3f9e",
    "ok": "#0a8a47", "bad": "#c81e35", "warn": "#a86200",
    "ruler": {"vswr": "#1f4e79", "loss": "#138a72", "l360": "#d38b14", "d0": "#6b3fa0", "d": "#6b3fa0",
              "K": "#1f4e79", "kappa": "#138a72", "rc": "#c0392b", "ml": "#d38b14"},
    "grey": "#c3cad3",
}


def qss(t):
    """Qt style sheet for the main window."""
    return f"""
    QWidget {{ background: {t['bg']}; color: {t['text']}; font-family: 'Segoe UI'; font-size: 9.5pt; }}
    QFrame#panel, QWidget#panel {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 6px; }}
    QLabel#h1 {{ font-size: 15pt; font-weight: 600; }}
    QLabel#h2 {{ font-size: 11pt; font-weight: 600; color: {t['accent']}; }}
    QLabel#muted {{ color: {t['muted']}; }}
    QLabel#mono, QLabel#num, QLineEdit#num {{ font-family: Consolas, 'Cascadia Mono', monospace; }}
    QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QPlainTextEdit, QTableWidget {{
        background: {t['panel2']}; border: 1px solid {t['border']}; border-radius: 4px; padding: 3px 5px;
        selection-background-color: {t['accent']}; }}
    QLineEdit[invalid="true"] {{ border: 1px solid {t['bad']}; }}
    QPushButton {{ background: {t['panel2']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 5px 12px; }}
    QPushButton:hover {{ border-color: {t['accent']}; }}
    QPushButton#primary {{ background: {t['accent']}; color: {t['bg']}; font-weight: 600; border: none; }}
    QPushButton#card {{ text-align: left; padding: 14px; min-height: 64px; background: {t['card']};
        border: 1px solid {t['border']}; border-radius: 8px; font-size: 10pt; }}
    QPushButton#card:hover {{ border: 1px solid {t['accent']}; }}
    QTabWidget::pane {{ border: 1px solid {t['border']}; border-radius: 4px; }}
    QTabBar::tab {{ background: {t['panel']}; padding: 6px 12px; border: 1px solid {t['border']}; border-bottom: none; }}
    QTabBar::tab:selected {{ background: {t['panel2']}; color: {t['accent']}; }}
    QToolTip {{ background: {t['panel2']}; color: {t['text']}; border: 1px solid {t['accent']}; padding: 4px; }}
    QScrollArea {{ border: none; }}
    QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {t['muted']}; border-radius: 3px;
        background: {t['panel2']}; }}
    QCheckBox::indicator:checked {{ background: {t['accent']}; border-color: {t['accent']}; }}
    QMenuBar, QMenu {{ background: {t['panel']}; }}
    QMenu::item:selected {{ background: {t['panel2']}; color: {t['accent']}; }}
    QStatusBar {{ background: {t['panel']}; color: {t['muted']}; }}
    """
