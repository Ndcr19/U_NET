import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from tqdm import tqdm

class NPYtoImageConverter:
    """
    Convierte archivos .npy de MRIs y segmentaciones a imágenes visualizables
    """
    
    def __init__(self, base_path):
        """
        Args:
            base_path: Ruta base donde están las carpetas MRIs y Segmentations
        """
        self.base_path = Path(base_path)
        self.mris_path = self.base_path / 'MRIs'
        self.segmentations_path = self.base_path / 'Segmentations'
        
        # Crear carpetas para las imágenes convertidas
        self.output_base = self.base_path / 'Imagenes_Visualizables'
        self.output_mris = self.output_base / 'MRIs_PNG'
        self.output_segmentations = self.output_base / 'Segmentations_PNG'
        self.output_overlay = self.output_base / 'Overlay_PNG'
        
        self._create_output_directories()
    
    def _create_output_directories(self):
        """Crea las carpetas de salida si no existen"""
        self.output_mris.mkdir(parents=True, exist_ok=True)
        self.output_segmentations.mkdir(parents=True, exist_ok=True)
        self.output_overlay.mkdir(parents=True, exist_ok=True)
        print(f"✓ Carpetas creadas en: {self.output_base}")
    
    def get_file_pairs(self):
        """Obtiene pares de archivos MRI-Segmentación"""
        mri_files = sorted([f for f in os.listdir(self.mris_path) if f.endswith('.npy')])
        
        pairs = []
        for mri_file in mri_files:
            # Extraer el índice del archivo (ej: "brain_001.npy" -> "001.npy")
            idx = mri_file.split('_')[-1]
            seg_file = f'segm_{idx}'
            
            mri_full = self.mris_path / mri_file
            seg_full = self.segmentations_path / seg_file
            
            if seg_full.exists():
                pairs.append((mri_full, seg_full, idx))
        
        return pairs
    
    def normalize_image(self, img):
        """Normaliza la imagen al rango [0, 255]"""
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img_norm = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
        else:
            img_norm = np.zeros_like(img, dtype=np.uint8)
        return img_norm
    
    def convert_mri(self, npy_path, output_path):
        """Convierte un archivo .npy de MRI a PNG"""
        img = np.load(npy_path)
        img_norm = self.normalize_image(img)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(img_norm, cmap='gray')
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=100)
        plt.close()
    
    def convert_segmentation(self, npy_path, output_path):
        """Convierte un archivo .npy de segmentación a PNG con colores"""
        mask = np.load(npy_path)
        
        # Crear mapa de colores para las diferentes clases
        # 0: fondo (negro), 1: clase 1 (rojo), 2: clase 2 (verde)
        colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        colored_mask[mask == 1] = [255, 0, 0]    # Rojo
        colored_mask[mask == 2] = [0, 255, 0]    # Verde
        
        plt.figure(figsize=(10, 10))
        plt.imshow(colored_mask)
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=100)
        plt.close()
    
    def convert_overlay(self, mri_path, seg_path, output_path):
        """Crea una imagen overlay con MRI y segmentación"""
        img = np.load(mri_path)
        mask = np.load(seg_path)
        
        img_norm = self.normalize_image(img)
        
        fig, axes = plt.subplots(1, 3, figsize=(30, 10))
        
        # MRI original
        axes[0].imshow(img_norm, cmap='gray')
        axes[0].set_title('MRI Original', fontsize=16)
        axes[0].axis('off')
        
        # Segmentación
        axes[1].imshow(mask, cmap='jet')
        axes[1].set_title('Segmentación', fontsize=16)
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(img_norm, cmap='gray')
        axes[2].imshow(mask, alpha=0.4, cmap='jet')
        axes[2].set_title('Overlay', fontsize=16)
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight', dpi=100)
        plt.close()
    
    def convert_all(self, create_overlay=True):
        """Convierte todos los archivos .npy a imágenes"""
        pairs = self.get_file_pairs()
        
        if not pairs:
            print("❌ No se encontraron archivos .npy para convertir")
            return
        
        print(f"📁 Encontrados {len(pairs)} pares de archivos")
        print(f"🔄 Iniciando conversión...\n")
        
        for mri_path, seg_path, idx in tqdm(pairs, desc="Convirtiendo"):
            # Nombres de salida
            base_name = idx.replace('.npy', '')
            mri_output = self.output_mris / f'mri_{base_name}.png'
            seg_output = self.output_segmentations / f'seg_{base_name}.png'
            overlay_output = self.output_overlay / f'overlay_{base_name}.png'
            
            # Convertir MRI
            self.convert_mri(mri_path, mri_output)
            
            # Convertir Segmentación
            self.convert_segmentation(seg_path, seg_output)
            
            # Crear Overlay
            if create_overlay:
                self.convert_overlay(mri_path, seg_path, overlay_output)
        
        print(f"\n✅ Conversión completada!")
        print(f"📂 Imágenes guardadas en: {self.output_base}")
        print(f"   - MRIs: {len(list(self.output_mris.glob('*.png')))} imágenes")
        print(f"   - Segmentaciones: {len(list(self.output_segmentations.glob('*.png')))} imágenes")
        if create_overlay:
            print(f"   - Overlays: {len(list(self.output_overlay.glob('*.png')))} imágenes")
    
    def show_sample(self, index=0):
        """Muestra una muestra de las imágenes convertidas"""
        pairs = self.get_file_pairs()
        if not pairs or index >= len(pairs):
            print("❌ Índice fuera de rango")
            return
        
        mri_path, seg_path, idx = pairs[index]
        
        img = np.load(mri_path)
        mask = np.load(seg_path)
        
        print(f"\n📊 Información de la muestra {index}:")
        print(f"   MRI shape: {img.shape}, dtype: {img.dtype}")
        print(f"   MRI range: [{img.min():.2f}, {img.max():.2f}]")
        print(f"   Mask shape: {mask.shape}, dtype: {mask.dtype}")
        print(f"   Mask classes: {np.unique(mask)}")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('MRI')
        axes[0].axis('off')
        
        axes[1].imshow(mask, cmap='jet')
        axes[1].set_title('Segmentación')
        axes[1].axis('off')
        
        axes[2].imshow(img, cmap='gray')
        axes[2].imshow(mask, alpha=0.4, cmap='jet')
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()


# ============================================
# USO DEL SCRIPT
# ============================================

if __name__ == "__main__":
    # Ruta base de tu proyecto
    BASE_PATH = r"D:\Lab_U_NET\MRIs"
    
    # Crear el conversor
    converter = NPYtoImageConverter(BASE_PATH)
    
    # Mostrar una muestra antes de convertir (opcional)
    print("🔍 Mostrando muestra de datos...")
    converter.show_sample(index=0)
    
    # Convertir todos los archivos
    converter.convert_all(create_overlay=True)
    
    print("\n" + "="*60)
    print("🎉 ¡Proceso completado exitosamente!")
    print("="*60)