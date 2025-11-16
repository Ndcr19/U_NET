import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import pandas as pd
import os
import PyQt5
import random  



# ============================================
# ARQUITECTURA U-NET
# ============================================

def conv3x3_bn(ci, co):
    """Bloque convolucional 3x3 con BatchNorm y ReLU"""
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=True)
    )


def encoder_conv(ci, co):
    """Bloque del encoder con MaxPool y dos convoluciones"""
    return nn.Sequential(
        nn.MaxPool2d(2),
        conv3x3_bn(ci, co),
        conv3x3_bn(co, co),
    )


class deconv(nn.Module):
    """Bloque del decoder con ConvTranspose y skip connections"""
    def __init__(self, ci, co):
        super(deconv, self).__init__()
        self.upsample = nn.ConvTranspose2d(ci, co, 2, stride=2)
        self.conv1 = conv3x3_bn(ci, co)
        self.conv2 = conv3x3_bn(co, co)
    
    def forward(self, x1, x2):
        x1 = self.upsample(x1)
        diffX = x2.size()[2] - x1.size()[2]
        diffY = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, (diffX, 0, diffY, 0))
        # Concatenar tensores (skip connection)
        x = torch.cat([x2, x1], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class UNet(nn.Module):
    """Red U-NET para segmentación de imágenes médicas"""
    def __init__(self, n_classes=3, in_ch=1):
        super().__init__()
        
        # Número de filtros en cada etapa
        c = [16, 32, 64, 128]
        
        # Primera capa del encoder
        self.conv1 = nn.Sequential(
            conv3x3_bn(in_ch, c[0]),
            conv3x3_bn(c[0], c[0]),
        )
        
        # Capas del encoder
        self.conv2 = encoder_conv(c[0], c[1])
        self.conv3 = encoder_conv(c[1], c[2])
        self.conv4 = encoder_conv(c[2], c[3])
        
        # Capas del decoder
        self.deconv1 = deconv(c[3], c[2])
        self.deconv2 = deconv(c[2], c[1])
        self.deconv3 = deconv(c[1], c[0])
        
        # Capa final para generar la máscara
        self.out = nn.Conv2d(c[0], n_classes, 3, padding=1)
    
    def forward(self, x):
        # Encoder (con skip connections guardadas)
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x = self.conv4(x3)
        
        # Decoder (usando skip connections)
        x = self.deconv1(x, x3)
        x = self.deconv2(x, x2)
        x = self.deconv3(x, x1)
        x = self.out(x)
        return x


# ============================================
# DATASET PERSONALIZADO
# ============================================

class MRIDataset(Dataset):
    """Dataset para cargar imágenes PNG y máscaras de segmentación"""
    
    def __init__(self, images_dir, masks_dir, target_size=(394, 394), n_classes=3):
        """
        Args:
            images_dir: Carpeta con las imágenes MRI en PNG
            masks_dir: Carpeta con las máscaras de segmentación en PNG
            target_size: Tamaño objetivo para redimensionar (394, 394)
            n_classes: Número de clases (3 por defecto: fondo, clase1, clase2)
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.target_size = target_size
        self.n_classes = n_classes
        
        # Obtener lista de archivos
        self.image_files = sorted([f for f in os.listdir(self.images_dir) if f.endswith('.png')])
        
        print(f"✓ Dataset inicializado con {len(self.image_files)} imágenes")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Cargar imagen MRI
        img_name = self.image_files[idx]
        img_path = self.images_dir / img_name

        # Construir nombre de la máscara correspondiente
        mask_name = img_name.replace('mri_', 'seg_')
        mask_path = self.masks_dir / mask_name

        # Cargar imagen y máscara
        img = Image.open(img_path).convert("L")   # Escala de grises
        mask = Image.open(mask_path).convert("RGB")

        # Redimensionar primero
        img = img.resize(self.target_size, Image.BILINEAR)
        mask = mask.resize(self.target_size, Image.NEAREST)

        # -------- DATA AUGMENTATION (misma transformación en img y mask) --------
        # Rotación 0, 90, 180, 270 grados
        k = random.randint(0, 3)  # número de rotaciones de 90 grados
        if k > 0:
            img = img.rotate(90 * k)
            mask = mask.rotate(90 * k)

        # Flip horizontal
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # Flip vertical
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        # ------------------------------------------------------------------------

        # Convertir a numpy
        img = np.array(img, dtype=np.float32)

        # Normalizar a [0, 1]
        img = img / 255.0

        # Convertir a tensor: (H, W) -> (1, H, W)
        img_tensor = torch.from_numpy(img).unsqueeze(0)

        # Máscara a numpy
        mask = np.array(mask)

        # Convertir colores RGB a clases
        mask_class = np.zeros(mask.shape[:2], dtype=np.int64)
        mask_class[(mask[:, :, 0] > 200) & (mask[:, :, 1] < 50)] = 1  # Rojo
        mask_class[(mask[:, :, 1] > 200) & (mask[:, :, 0] < 50)] = 2  # Verde

        # One-hot encoding
        mask_oh = (np.arange(self.n_classes) == mask_class[..., None]).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_oh).permute(2, 0, 1)

        return img_tensor, mask_tensor


# ============================================
# FUNCIONES DE MÉTRICAS Y ENTRENAMIENTO
# ============================================

def iou(outputs, labels):
    """Calcula el Intersection over Union (IoU)"""
    # Aplicar sigmoid y convertir a binario
    outputs = torch.sigmoid(outputs) > 0.5
    labels = labels > 0.5
    
    SMOOTH = 1e-6
    B, N, H, W = outputs.shape
    ious = []
    
    # Calcular IoU para cada clase (excepto background)
    for i in range(1, N):
        _out = outputs[:, i, :, :]
        _labs = labels[:, i, :, :]
        
        intersection = (_out & _labs).float().sum((1, 2))
        union = (_out | _labs).float().sum((1, 2))
        iou_score = (intersection + SMOOTH) / (union + SMOOTH)
        ious.append(iou_score.mean().item())
    
    return np.mean(ious) if ious else 0.0


class UNetTrainer:
    """Clase para entrenar y evaluar U-NET"""
    
    def __init__(self, images_dir, masks_dir, model_save_path='unet_model.pth'):
        """
        Args:
            images_dir: Ruta a las imágenes MRI en PNG
            masks_dir: Ruta a las máscaras de segmentación en PNG
            model_save_path: Ruta donde guardar el modelo entrenado
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🖥️  Usando dispositivo: {self.device}")
        
        self.model_save_path = model_save_path
        
        # Crear dataset completo
        full_dataset = MRIDataset(images_dir, masks_dir)
        
        # Dividir en train/test (90% train, 10% test)
        train_size = int(0.9 * len(full_dataset))
        test_size = len(full_dataset) - train_size
        
        self.train_dataset, self.test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, test_size]
        )
        
        print(f"📊 Train: {len(self.train_dataset)} | Test: {len(self.test_dataset)}")
        
        # Crear dataloaders
        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=4, 
            shuffle=True, 
            pin_memory=True,
            num_workers=0  # Cambiar a 2-4 si tienes problemas de velocidad
        )
        
        self.test_loader = DataLoader(
            self.test_dataset, 
            batch_size=8, 
            pin_memory=True,
            num_workers=0
        )
        
        # Inicializar modelo
        self.model = UNet(n_classes=3, in_ch=1).to(self.device)
        print(f"✓ Modelo U-NET inicializado")
    
    def train(self, epochs=50, lr=3e-4, live_plot=False, save_history=True, epoch_callback=None):
        """
        Entrena el modelo U-NET
        
        Args:
            epochs: Número de épocas
            lr: Learning rate
            live_plot: Si True, muestra una gráfica en tiempo real durante el entrenamiento
            save_history: Si True, guarda la gráfica final en training_history.png
            epoch_callback: función opcional que se llamará al final de cada época
                        con (epoch, epochs, metrics_dict)

        Returns:
            hist: Diccionario con historial de métricas
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        
        hist = {
            'loss': [], 
            'iou': [], 
            'test_loss': [], 
            'test_iou': []
        }
        
        # Configuración de gráfica en tiempo real (opcional)
        fig = None
        ax1, ax2 = None, None
        if live_plot:
            plt.ion()
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        print(f"\n🚀 Iniciando entrenamiento por {epochs} épocas...")
        print("="*70)
        
        for epoch in range(1, epochs + 1):
            # ==================== ENTRENAMIENTO ====================
            self.model.train()
            train_loss, train_iou = [], []
            
            bar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{epochs} [TRAIN]")
            for imgs, masks in bar:
                imgs, masks = imgs.to(self.device), masks.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(imgs)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                iou_score = iou(outputs, masks)
                train_loss.append(loss.item())
                train_iou.append(iou_score)
                
                bar.set_postfix({
                    'loss': f'{np.mean(train_loss):.4f}',
                    'iou': f'{np.mean(train_iou):.4f}'
                })
            
            # ==================== VALIDACIÓN ====================
            self.model.eval()
            test_loss, test_iou = [], []
            
            bar = tqdm(self.test_loader, desc=f"Epoch {epoch}/{epochs} [TEST] ")
            with torch.no_grad():
                for imgs, masks in bar:
                    imgs, masks = imgs.to(self.device), masks.to(self.device)
                    
                    outputs = self.model(imgs)
                    loss = criterion(outputs, masks)
                    iou_score = iou(outputs, masks)
                    
                    test_loss.append(loss.item())
                    test_iou.append(iou_score)
                    
                    bar.set_postfix({
                        'loss': f'{np.mean(test_loss):.4f}',
                        'iou': f'{np.mean(test_iou):.4f}'
                    })
            
            # Guardar métricas
            hist['loss'].append(np.mean(train_loss))
            hist['iou'].append(np.mean(train_iou))
            hist['test_loss'].append(np.mean(test_loss))
            hist['test_iou'].append(np.mean(test_iou))
            
            # Actualizar gráfica en tiempo real
            if live_plot and fig is not None:
                ax1.clear()
                ax2.clear()
                
                ax1.plot(hist['loss'], label='Train Loss', linewidth=2)
                ax1.plot(hist['test_loss'], label='Test Loss', linewidth=2)
                ax1.set_xlabel('Época', fontsize=12)
                ax1.set_ylabel('Loss', fontsize=12)
                ax1.set_title('Pérdida durante el entrenamiento', fontsize=14, fontweight='bold')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                ax2.plot(hist['iou'], label='Train IoU', linewidth=2)
                ax2.plot(hist['test_iou'], label='Test IoU', linewidth=2)
                ax2.set_xlabel('Época', fontsize=12)
                ax2.set_ylabel('IoU', fontsize=12)
                ax2.set_title('IoU durante el entrenamiento', fontsize=14, fontweight='bold')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                fig.tight_layout()
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(0.01)
            
            # Resumen de época
            print(f"\n📈 Época {epoch}/{epochs} completada:")
            print(f"   Train -> Loss: {hist['loss'][-1]:.4f} | IoU: {hist['iou'][-1]:.4f}")
            print(f"   Test  -> Loss: {hist['test_loss'][-1]:.4f} | IoU: {hist['test_iou'][-1]:.4f}")
            print("="*70)

                    # Callback a la UI (si se proporciona)
            if epoch_callback is not None:
                metrics = {
                    "train_loss": hist["loss"][-1],
                    "train_iou": hist["iou"][-1],
                    "test_loss": hist["test_loss"][-1],
                    "test_iou": hist["test_iou"][-1],
                }
                epoch_callback(epoch, epochs, metrics)
        
        # Guardar modelo entrenado
        self.save_model()
        
        # Mostrar y/o guardar gráficas finales
        if save_history:
            self.plot_history(hist)
        elif live_plot:
            plt.ioff()
            plt.show(block=False)
        
        return hist
    
    def save_model(self):
        """Guarda los pesos del modelo entrenado"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_architecture': 'UNet',
            'n_classes': 3,
            'in_channels': 1
        }, self.model_save_path)
        print(f"💾 Modelo guardado en: {self.model_save_path}")
    
    def load_model(self, path=None):
        """Carga un modelo previamente entrenado"""
        if path is None:
            path = self.model_save_path
        
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"✓ Modelo cargado desde: {path}")
    
    def plot_history(self, hist):
        """Muestra y guarda gráficas de entrenamiento"""
        df = pd.DataFrame(hist)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Gráfica de Loss
        ax1.plot(df['loss'], label='Train Loss', linewidth=2)
        ax1.plot(df['test_loss'], label='Test Loss', linewidth=2)
        ax1.set_xlabel('Época', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Pérdida durante el entrenamiento', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfica de IoU
        ax2.plot(df['iou'], label='Train IoU', linewidth=2)
        ax2.plot(df['test_iou'], label='Test IoU', linewidth=2)
        ax2.set_xlabel('Época', fontsize=12)
        ax2.set_ylabel('IoU', fontsize=12)
        ax2.set_title('IoU durante el entrenamiento', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
        print(f"📊 Gráficas guardadas en: training_history.png")
        plt.show()
    
    def predict(self, image_path, save_result=True):
        """
        Realiza predicción sobre una imagen nueva
        
        Args:
            image_path: Ruta a la imagen MRI
            save_result: Si True, guarda la predicción
        """
        self.model.eval()
        
        # Cargar y preprocesar imagen
        img = Image.open(image_path).convert('L')
        img = img.resize((394, 394), Image.BILINEAR)
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        
        # Predicción
        with torch.no_grad():
            output = self.model(img_tensor)[0]
            pred_mask = torch.argmax(output, axis=0)
        
        # Visualizar
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        ax1.imshow(img_array, cmap='gray')
        ax1.set_title('Imagen Original', fontsize=14)
        ax1.axis('off')
        
        ax2.imshow(pred_mask.cpu().numpy(), cmap='jet')
        ax2.set_title('Segmentación Predicha', fontsize=14)
        ax2.axis('off')
        
        plt.tight_layout()
        
        if save_result:
            result_path = Path(image_path).stem + '_prediction.png'
            plt.savefig(result_path, dpi=150, bbox_inches='tight')
            print(f"✓ Predicción guardada en: {result_path}")
        
        plt.show()
        
        return pred_mask.cpu().numpy()



class UNetInference:
    """Clase ligera para hacer inferencia con U-NET usando solo un modelo .pth"""
    def __init__(self, model_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥️  (Inferencia) Usando dispositivo: {self.device}")

        # Crear modelo y cargar pesos
        self.model = UNet(n_classes=3, in_ch=1).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)

        # Soporta dos formatos: dict con 'model_state_dict' o solo state_dict
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()
        print(f"✓ Modelo de inferencia cargado desde: {model_path}")

    def predict(self, image_path, save_result=True):
        """Realiza predicción sobre una imagen nueva"""
        self.model.eval()

        # Mismo preprocesamiento que en UNetTrainer.predict
        img = Image.open(image_path).convert("L")
        img = img.resize((394, 394), Image.BILINEAR)
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(img_tensor)[0]
            pred_mask = torch.argmax(output, axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        ax1.imshow(img_array, cmap="gray")
        ax1.set_title("Imagen Original", fontsize=14)
        ax1.axis("off")

        ax2.imshow(pred_mask.cpu().numpy(), cmap="jet")
        ax2.set_title("Segmentación Predicha", fontsize=14)
        ax2.axis("off")

        plt.tight_layout()

        if save_result:
            result_path = Path(image_path).stem + "_prediction.png"
            plt.savefig(result_path, dpi=150, bbox_inches="tight")
            print(f"✓ Predicción guardada en: {result_path}")

        plt.show()

        return pred_mask.cpu().numpy()


# ============================================
# EJEMPLO DE USO
# ============================================

if __name__ == "__main__":
    # Rutas a tus datos
    IMAGES_DIR = r"D:\Lab_U_NET\MRIs\Imagenes_Visualizables\MRIs_PNG"
    MASKS_DIR = r"D:\Lab_U_NET\MRIs\Imagenes_Visualizables\Segmentations_PNG"
    MODEL_PATH = "unet_brain_mri.pth"
    
    # Crear trainer
    trainer = UNetTrainer(IMAGES_DIR, MASKS_DIR, MODEL_PATH)
    
    # Entrenar modelo
    history = trainer.train(epochs=50, lr=3e-4)
    
    # Hacer predicción con una imagen de prueba
    # test_image = IMAGES_DIR + "/mri_001.png"
    # trainer.predict(test_image, save_result=True)
    
    print("\n" + "="*70)
    print("✅ Entrenamiento completado exitosamente!")
    print(f"📁 Modelo guardado en: {MODEL_PATH}")
    print("="*70)