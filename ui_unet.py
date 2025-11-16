import sys
import os
from pathlib import Path

# IMPORTAR TORCH / U_NET ANTES QUE PyQt5
from U_NET import UNetTrainer, UNetInference  # esto importa torch dentro de U_NET

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QTabWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QFileDialog,
    QSpinBox,
    QDoubleSpinBox,
    QTextEdit,
    QProgressBar,
    QMessageBox,
    QGroupBox,
)

##self.inference_model = None


class TrainWorker(QThread):
    """
    Hilo para ejecutar el entrenamiento sin congelar la interfaz.
    Nota: ahora mismo solo avisa inicio/fin, porque UNetTrainer
    no expone callbacks por época. Más adelante se puede mejorar.
    """
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()
    progress_signal = pyqtSignal(int, int, float, float, float, float)  
    # epoch, total_epochs, train_loss, train_iou, test_loss, test_iou

    def __init__(self, images_dir, masks_dir, model_path, epochs, lr, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.model_path = model_path
        self.epochs = epochs
        self.lr = lr

    def run(self):
        try:
            self.log_signal.emit("Creando UNetTrainer...")
            trainer = UNetTrainer(self.images_dir, self.masks_dir, self.model_path)

            self.log_signal.emit(
                f"Iniciando entrenamiento:\n"
                f"  Épocas: {self.epochs}\n"
                f"  LR: {self.lr}\n"
                f"  Modelo: {self.model_path}\n"
                f"Por favor, espera. El progreso detallado se mostrará en la consola/tqdm."
            )

            # --- callback por época para actualizar barra y log ---
            def epoch_cb(epoch, total_epochs, metrics):
                self.progress_signal.emit(
                    epoch,
                    total_epochs,
                    metrics["train_loss"],
                    metrics["train_iou"],
                    metrics["test_loss"],
                    metrics["test_iou"],
                )
            # -------------------------------------------------------

            history = trainer.train(
                epochs=self.epochs,
                lr=self.lr,
                live_plot=False,    # no abrir matplotlib en el hilo
                save_history=False,
                epoch_callback=epoch_cb,
            )

            self.log_signal.emit("Entrenamiento finalizado.")
            self.log_signal.emit(f"Histórico de entrenamiento: {history}")
        except Exception as e:
            self.log_signal.emit(f"Error durante el entrenamiento: {e}")
        finally:
            self.finished_signal.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("U-NET Brain MRI - Entrenamiento y Prueba")
        self.resize(900, 600)

        self.train_worker = None
        self.inference_model = None
        self.current_image_path = None

        self._setup_ui()

    # -------------------------------------------------
    # UI SETUP
    # -------------------------------------------------
    def _setup_ui(self):
        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        # Pestaña Entrenamiento
        self.train_tab = QWidget()
        self._setup_train_tab()
        tabs.addTab(self.train_tab, "Entrenamiento")

        # Pestaña Prueba / Inferencia
        self.test_tab = QWidget()
        self._setup_test_tab()
        tabs.addTab(self.test_tab, "Prueba")

    # ----------------- ENTRENAMIENTO -----------------
    def _setup_train_tab(self):
        layout = QVBoxLayout(self.train_tab)

        # Config paths
        paths_group = QGroupBox("Rutas de datos y modelo")
        paths_layout = QFormLayout()

        self.le_images_dir = QLineEdit()
        self.le_images_dir.setText(
            r"D:\Lab_U_NET\MRIs\Imagenes_Visualizables\MRIs_PNG"
        )
        btn_images_dir = QPushButton("Examinar...")
        btn_images_dir.clicked.connect(self._browse_images_dir)
        h_images = QHBoxLayout()
        h_images.addWidget(self.le_images_dir)
        h_images.addWidget(btn_images_dir)
        paths_layout.addRow(QLabel("Carpeta MRIs PNG:"), h_images)

        self.le_masks_dir = QLineEdit()
        self.le_masks_dir.setText(
            r"D:\Lab_U_NET\MRIs\Imagenes_Visualizables\Segmentations_PNG"
        )
        btn_masks_dir = QPushButton("Examinar...")
        btn_masks_dir.clicked.connect(self._browse_masks_dir)
        h_masks = QHBoxLayout()
        h_masks.addWidget(self.le_masks_dir)
        h_masks.addWidget(btn_masks_dir)
        paths_layout.addRow(QLabel("Carpeta Máscaras PNG:"), h_masks)

        self.le_model_path = QLineEdit()
        self.le_model_path.setText("unet_brain_mri.pth")
        btn_model_path = QPushButton("Examinar...")
        btn_model_path.clicked.connect(self._browse_model_save_path)
        h_model = QHBoxLayout()
        h_model.addWidget(self.le_model_path)
        h_model.addWidget(btn_model_path)
        paths_layout.addRow(QLabel("Archivo modelo (.pth):"), h_model)

        paths_group.setLayout(paths_layout)
        layout.addWidget(paths_group)

        # Hyperparámetros
        hp_group = QGroupBox("Hiperparámetros")
        hp_layout = QFormLayout()

        self.sb_epochs = QSpinBox()
        self.sb_epochs.setRange(1, 1000)
        self.sb_epochs.setValue(10)

        # Nota: batch_size está fijo en UNetTrainer (16).
        # Lo dejamos solo como recordatorio visual.
        self.sb_batch_size = QSpinBox()
        self.sb_batch_size.setRange(1, 64)
        self.sb_batch_size.setValue(4)
        self.sb_batch_size.setEnabled(False)

        self.dsb_lr = QDoubleSpinBox()
        self.dsb_lr.setDecimals(6)
        self.dsb_lr.setRange(1e-6, 1e-1)
        self.dsb_lr.setValue(3e-4)
        self.dsb_lr.setSingleStep(1e-4)

        hp_layout.addRow(QLabel("Épocas:"), self.sb_epochs)
        hp_layout.addRow(QLabel("Batch size (actualmente fijo en 16):"), self.sb_batch_size)
        hp_layout.addRow(QLabel("Learning rate:"), self.dsb_lr)

        hp_group.setLayout(hp_layout)
        layout.addWidget(hp_group)

        # Controles de entrenamiento
        btn_layout = QHBoxLayout()
        self.btn_start_train = QPushButton("Iniciar entrenamiento")
        self.btn_start_train.clicked.connect(self._start_training)
        btn_layout.addWidget(self.btn_start_train)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # Barra de progreso simple (por ahora solo 0/100 y mensaje)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # modo indeterminado mientras entrena
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Log de texto
        self.te_log = QTextEdit()
        self.te_log.setReadOnly(True)
        layout.addWidget(self.te_log)

    def _browse_images_dir(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Seleccionar carpeta de MRIs (PNG)"
        )
        if directory:
            self.le_images_dir.setText(directory)

    def _browse_masks_dir(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Seleccionar carpeta de Máscaras (PNG)"
        )
        if directory:
            self.le_masks_dir.setText(directory)

    def _browse_model_save_path(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Seleccionar archivo donde guardar el modelo", "unet_brain_mri.pth",
            "Model files (*.pth);;All files (*.*)"
        )
        if path:
            self.le_model_path.setText(path)

    def _append_log(self, text):
        self.te_log.append(text)
        self.te_log.moveCursor(self.te_log.textCursor().End)

    def _start_training(self):
        if self.train_worker is not None and self.train_worker.isRunning():
            QMessageBox.warning(self, "Entrenamiento en curso",
                                "Ya hay un entrenamiento en ejecución.")
            return

        images_dir = self.le_images_dir.text().strip()
        masks_dir = self.le_masks_dir.text().strip()
        model_path = self.le_model_path.text().strip()

        if not images_dir or not masks_dir:
            QMessageBox.warning(self, "Faltan rutas",
                                "Por favor, especifica las carpetas de MRIs y máscaras.")
            return

        if not os.path.isdir(images_dir):
            QMessageBox.warning(self, "Ruta inválida",
                                f"La carpeta de MRIs no existe:\n{images_dir}")
            return

        if not os.path.isdir(masks_dir):
            QMessageBox.warning(self, "Ruta inválida",
                                f"La carpeta de máscaras no existe:\n{masks_dir}")
            return

        epochs = self.sb_epochs.value()
        lr = float(self.dsb_lr.value())

        self._append_log("=" * 60)
        self._append_log("Preparando entrenamiento...")
        self._append_log(f"MRIs: {images_dir}")
        self._append_log(f"Máscaras: {masks_dir}")
        self._append_log(f"Modelo: {model_path}")
        self._append_log(f"Épocas: {epochs} | LR: {lr}")
        self._append_log("Iniciando hilo de entrenamiento...")

        self.btn_start_train.setEnabled(False)

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, epochs)
        self.progress_bar.setValue(0)

        self.train_worker = TrainWorker(
            images_dir=images_dir,
            masks_dir=masks_dir,
            model_path=model_path,
            epochs=epochs,
            lr=lr,
        )
        self.train_worker.log_signal.connect(self._append_log)
        self.train_worker.progress_signal.connect(self._on_train_progress)  # <- nueva
        self.train_worker.finished_signal.connect(self._on_training_finished)
        self.train_worker.start()

    def _on_training_finished(self):
        self._append_log("Entrenamiento terminado (hilo finalizado).")
        self.progress_bar.setVisible(False)
        self.btn_start_train.setEnabled(True)

    # ----------------- PRUEBA / INFERENCIA -----------------
    def _setup_test_tab(self):
        layout = QVBoxLayout(self.test_tab)

        # --- Configuración de modelo (.pth) ---
        config_group = QGroupBox("Modelo para prueba")
        config_layout = QFormLayout()

        self.le_model_load_path = QLineEdit()
        self.le_model_load_path.setText("unet_brain_mri.pth")
        btn_model_load = QPushButton("Examinar...")
        btn_model_load.clicked.connect(self._browse_model_load_path)
        h_model_load = QHBoxLayout()
        h_model_load.addWidget(self.le_model_load_path)
        h_model_load.addWidget(btn_model_load)
        config_layout.addRow(QLabel("Archivo de pesos (.pth):"), h_model_load)

        btn_load_model = QPushButton("Cargar modelo")
        btn_load_model.clicked.connect(self._load_model_for_inference)
        config_layout.addRow(btn_load_model)

        config_group.setLayout(config_layout)
        layout.addWidget(config_group)

        # --- Selección de imagen y predicción ---
        pred_group = QGroupBox("Predicción sobre una imagen")
        pred_layout = QFormLayout()

        self.le_image_path = QLineEdit()
        btn_image_browse = QPushButton("Seleccionar imagen MRI...")
        btn_image_browse.clicked.connect(self._browse_test_image)
        h_image = QHBoxLayout()
        h_image.addWidget(self.le_image_path)
        h_image.addWidget(btn_image_browse)
        pred_layout.addRow(QLabel("Imagen MRI (PNG/JPG):"), h_image)

        btn_predict = QPushButton("Segmentar")
        btn_predict.clicked.connect(self._run_prediction)
        pred_layout.addRow(btn_predict)

        pred_group.setLayout(pred_layout)
        layout.addWidget(pred_group)

        info_label = QLabel(
            "Nota: la predicción abrirá una ventana de Matplotlib con "
            "la imagen original y la segmentación predicha."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        layout.addStretch()


    def _browse_model_load_path(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo de pesos (.pth)",
            "unet_brain_mri.pth",
            "Model files (*.pth);;All files (*.*)"
        )
        if path:
            self.le_model_load_path.setText(path)

    def _load_model_for_inference(self):
        model_path = self.le_model_load_path.text().strip()

        if not os.path.isfile(model_path):
            QMessageBox.warning(
                self,
                "Modelo no encontrado",
                f"No se encontró el archivo de modelo:\n{model_path}"
            )
            return

        try:
            self.inference_model = UNetInference(model_path)
            QMessageBox.information(
                self,
                "Modelo cargado",
                f"Modelo cargado correctamente desde:\n{model_path}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error cargando modelo", str(e))

    def _browse_test_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar imagen MRI (PNG)",
            "", "Images (*.png *.jpg *.jpeg *.bmp);;All files (*.*)"
        )
        if path:
            self.le_image_path.setText(path)
            self.current_image_path = path

    def _on_train_progress(self, epoch, total_epochs, train_loss, train_iou, test_loss, test_iou):
        # Configurar barra de progreso de 0 a total_epochs
        self.progress_bar.setRange(0, total_epochs)
        self.progress_bar.setValue(epoch)

        # Mensaje corto en el log
        self._append_log(
            f"Época {epoch}/{total_epochs} -> "
            f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}, "
            f"Test Loss: {test_loss:.4f}, Test IoU: {test_iou:.4f}"
        )
    
    def _run_prediction(self):
        if self.inference_model is None:
            QMessageBox.warning(
                self,
                "Modelo no cargado",
                "Primero carga un modelo en la sección de arriba."
            )
            return

        image_path = self.le_image_path.text().strip()
        if not image_path or not os.path.isfile(image_path):
            QMessageBox.warning(
                self,
                "Imagen no válida",
                "Selecciona una imagen MRI válida."
            )
            return

        try:
            # La función predict ya muestra la figura de Matplotlib.
            self.inference_model.predict(image_path, save_result=True)
        except Exception as e:
            QMessageBox.critical(self, "Error en predicción", str(e))

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()