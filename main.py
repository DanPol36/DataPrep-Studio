from __future__ import annotations

import sys
from PyQt6.QtWidgets import QApplication

from dataprep.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("DataPrep Studio")
    app.setOrganizationName("DataPrep Studio")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
