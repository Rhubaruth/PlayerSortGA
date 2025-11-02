import sys
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QSpinBox, QPushButton, QListWidget, QMessageBox
)


class PlayerInputWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Player List Manager")
        self.setGeometry(100, 100, 640, 480)

        self.layout = QVBoxLayout()

        input_layout = QVBoxLayout()
        # Input area for name and rank
        player_input = QHBoxLayout()
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Player Name")
        self.rank_input = QSpinBox()
        self.rank_input.setRange(0, 99)
        self.rank_input.setPrefix("Rank: ")

        self.add_button = QPushButton("Add Player")
        self.add_button.clicked.connect(self.add_player)

        player_input.addWidget(self.name_input)
        player_input.addWidget(self.rank_input)
        player_input.addWidget(self.add_button)

        # Input for size of teams
        team_input = QHBoxLayout()
        self.teamsize_input = QSpinBox()
        self.teamsize_input.setRange(1, 99)
        self.teamsize_input.setPrefix("Team Size: ")
        # Display num of teams
        self.teamcount_input = QSpinBox()
        self.teamcount_input.setRange(1, 99)
        self.teamcount_input.setPrefix("Team Size: ")
        self.teamcount_input.setDisabled(True)

        team_input.addWidget(self.teamsize_input)
        team_input.addWidget(self.teamcount_input)

        input_layout.addLayout(player_input)
        input_layout.addLayout(team_input)
        self.layout.addLayout(input_layout)

        # List to display players
        self.player_list = QListWidget()
        self.player_list.setSelectionMode(
            QListWidget.SelectionMode.SingleSelection)
        self.layout.addWidget(self.player_list)

        # Remove button
        self.remove_button = QPushButton("Remove Selected Player")
        self.remove_button.clicked.connect(self.remove_player)
        self.layout.addWidget(self.remove_button)

        self.setLayout(self.layout)

    def add_player(self):
        name = self.name_input.text().strip()
        rank = self.rank_input.value()

        if not name:
            QMessageBox.warning(self, "Input Error",
                                "Player name cannot be empty.")
            return

        # Format: Name (Rank)
        display_text = f"{name} (Rank: {rank})"

        # Add player to list
        self.player_list.addItem(display_text)

        # Clear inputs
        self.name_input.clear()
        self.rank_input.setValue(0)

    def remove_player(self):
        selected_items = self.player_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "Selection Error",
                                "Please select a player to remove.")
            return
        for item in selected_items:
            self.player_list.takeItem(self.player_list.row(item))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PlayerInputWindow()
    window.show()
    sys.exit(app.exec())
