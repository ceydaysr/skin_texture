import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
import math

class SkinTextureAnalyzer:
    def __init__(self):
        #GLCM Parametreleri
        self.distances = [1]  # 1 piksel komşuluğu
        self.angles = [0, np.pi/4, np.pi/2, 3*np.pi/4] # 0, 45, 90, 135 derece
        self.levels = 64    #level 64 ayarladım 64x64 matris yani
    
    def preprocess_image(self, image_path):
        """
        Görüntüyü Türkçe karakter destekli şekilde yükler, griye çevirir 
        ve 64 seviyeye kuantize eder.
        """
        # --- TÜRKÇE KARAKTER DÜZELTMESİ ---
        # cv2.imread yerine bu yöntemi kullanıyoruz:
        try:
            with open(image_path, "rb") as f:
                bytes_data = bytearray(f.read())
                numpy_array = np.asarray(bytes_data, dtype=np.uint8)
                img = cv2.imdecode(numpy_array, cv2.IMREAD_COLOR)
        except Exception as e:
            raise ValueError(f"Dosya okunamadı (Yol hatası olabilir): {e}")

        if img is None:
            raise ValueError("Görüntü çözülemedi veya bozuk.")
        # ----------------------------------

        # Rapor Bölüm 3.1: Grayscale Conversion
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Rapor Bölüm 3.2.1: Quantization (Bin Size = 4)
        gray_quantized = (gray // 4).astype(np.uint8)
        
        return gray_quantized

    def calculate_glcm_features(self, image_path):
        # 1. Ön İşleme
        roi = self.preprocess_image(image_path)
        
        # 2. GLCM Matrisini Oluştur (scikit-image kullanılarak)
        # symmetric=True: i'den j'ye ve j'den i'ye ilişkiyi eşit sayar (standart).
        # normed=True: Matrisi olasılık değerlerine (0-1) çevirir.
        glcm = graycomatrix(roi, 
                            distances=self.distances, 
                            angles=self.angles, 
                            levels=self.levels, 
                            symmetric=True, 
                            normed=True)
        
        # 3. Öznitelik Çıkarımı (Feature Extraction) - Bölüm 3.3
        # graycoprops fonksiyonu (1, 4) boyutunda dizi döndürür (her açı için bir değer).
        # Biz bunların ortalamasını (mean) alarak "yön bağımsız" tek bir skor elde edeceğiz.
        
        contrast = graycoprops(glcm, 'contrast')
        homogeneity = graycoprops(glcm, 'homogeneity')
        energy = graycoprops(glcm, 'energy')
        correlation = graycoprops(glcm, 'correlation')
        
        features = {
            "contrast": np.mean(contrast),       # Düşük olması iyi
            "homogeneity": np.mean(homogeneity), # Yüksek olması iyi
            "energy": np.mean(energy),
            "correlation": np.mean(correlation)
        }
        
        return features

    def calculate_score(self, features):
        """
        GÜNCELLENMİŞ VERSİYON: Daha katı skorlama.
        Pürüzlü ciltleri daha çok cezalandırır.
        """
        contrast = features["contrast"]
        homogeneity = features["homogeneity"]
        
        # --- AYAR 1: Eşik Değerini Düşürdük (Hassasiyeti Artırdık) ---
        # Eskiden 100.0 idi. Şimdi 40.0 yaptık.
        # Artık contrast 40 olduğunda bile sistem onu "maksimum bozuk" kabul edecek.
        MAX_EXPECTED_CONTRAST = 40.0
        
        # Contrast Skoru (0.0 = Çok Kötü, 1.0 = Mükemmel)
        # Contrast arttıkça bu değer hızla 0'a düşer.
        normalized_contrast = min(contrast / MAX_EXPECTED_CONTRAST, 1.0)
        score_contrast = 1.0 - normalized_contrast
        
        # --- AYAR 2: Ağırlık Değişimi ---
        # Contrast (Pürüzlülük) cildi daha çok tanımladığı için ağırlığını artırdık.
        # %70 Contrast, %30 Homogeneity
        raw_score = (0.7 * score_contrast) + (0.3 * homogeneity)
        
        # --- AYAR 3: Karesel Ceza (Exponential Penalty) ---
        # Bu işlem yüksek puanları korur ama düşük/orta puanları ezer.
        # Örnek: Puan 0.6 ise -> 0.6 * 0.6 = 0.36 olur. (60 puandan 36 puana iner)
        final_score = (raw_score ** 2) * 100
        
        return round(final_score, 2)

# --- TEST KISMI ---
if __name__ == "__main__":
    analyzer = SkinTextureAnalyzer()
    
    # Buraya test etmek istediğin bir fotoğrafın yolunu yaz
    # Örn: "yuz.jpg" veya bir klasördeki dosya
    image_path = r"C:\Users\casper\OneDrive - comu.edu.tr\Masaüstü\texture_task_bs\test_images\smoth-2.jpg"
    
    try:
        # Analiz Et
        feats = analyzer.calculate_glcm_features(image_path)
        score = analyzer.calculate_score(feats)
        
        print(f"--- SONUÇLAR ({image_path}) ---")
        print(f"Contrast (Pürüzlülük): {feats['contrast']:.4f}")
        print(f"Homogeneity (Benzerlik): {feats['homogeneity']:.4f}")
        print(f"Energy: {feats['energy']:.4f}")
        print(f"Correlation: {feats['correlation']:.4f}")
        print("-" * 30)
        print(f"CİLT DOKUSU SKORU: {score} / 100")
        
    except Exception as e:
        print(f"Hata: {e}")
        print("Lütfen geçerli bir resim yolu girdiğinden emin ol.")