import cv2
import face_recognition
import numpy as np
import os
import pickle
from PIL import Image
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import time

class FaceRecognitionSystem:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.model_file = 'face_model.pkl'
        self.training_data_dir = 'training_data'
        self.is_recording = False
        self.cap = None
        
        # Criar diretório de dados de treinamento se não existir
        if not os.path.exists(self.training_data_dir):
            os.makedirs(self.training_data_dir)
    
    def collect_training_data(self, person_name, num_photos=20):
        """
        Coleta fotos de uma pessoa para treinamento
        """
        print(f"Coletando {num_photos} fotos para {person_name}...")
        
        # Criar diretório para a pessoa se não existir
        person_dir = os.path.join(self.training_data_dir, person_name)
        if not os.path.exists(person_dir):
            os.makedirs(person_dir)
        
        # Inicializar webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise Exception("Não foi possível abrir a webcam")
        
        photo_count = 0
        print("Pressione ESPAÇO para capturar uma foto, ESC para sair")
        
        while photo_count < num_photos:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detectar faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            # Desenhar retângulo ao redor da face detectada com melhor estilo
            for (x, y, w, h) in faces:
                # Cores mais suaves para coleta
                border_color = (100, 200, 255)  # Azul claro
                text_color = (255, 255, 255)    # Branco
                shadow_color = (0, 0, 0)        # Preto para sombra
                
                # Desenhar retângulo com borda mais grossa
                cv2.rectangle(frame, (x, y), (x+w, y+h), border_color, 3)
                
                # Preparar texto
                text = f"Foto {photo_count + 1}/{num_photos}"
                font = cv2.FONT_HERSHEY_DUPLEX
                font_scale = 0.8
                thickness = 2
                
                # Calcular posição do texto
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                text_x = x + (w - text_size[0]) // 2
                text_y = y - 15
                
                # Desenhar fundo para o texto
                padding = 5
                cv2.rectangle(frame, 
                             (text_x - padding, text_y - text_size[1] - padding), 
                             (text_x + text_size[0] + padding, text_y + padding), 
                             (50, 100, 200), cv2.FILLED)
                
                # Adicionar sombra ao texto
                cv2.putText(frame, text, (text_x + 1, text_y + 1), font, font_scale, shadow_color, thickness + 1)
                cv2.putText(frame, text, (text_x, text_y), font, font_scale, text_color, thickness)
            
            cv2.imshow('Coleta de Dados - Pressione ESPAÇO para capturar', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Espaço para capturar
                if len(faces) == 1:  # Apenas uma face detectada
                    # Salvar apenas a região da face
                    face_img = frame[y:y+h, x:x+w]
                    face_filename = os.path.join(person_dir, f"{person_name}_{photo_count + 1}.jpg")
                    cv2.imwrite(face_filename, face_img)
                    photo_count += 1
                    print(f"Foto {photo_count} capturada!")
                else:
                    print("Detecte exatamente uma face na imagem")
            elif key == 27:  # ESC para sair
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"Coleta concluída! {photo_count} fotos salvas para {person_name}")
    
    def train_model(self):
        """
        Treina o modelo de reconhecimento facial
        """
        print("Iniciando treinamento do modelo...")
        
        self.known_face_encodings = []
        self.known_face_names = []
        
        # Percorrer todas as pastas de pessoas
        for person_name in os.listdir(self.training_data_dir):
            person_dir = os.path.join(self.training_data_dir, person_name)
            if os.path.isdir(person_dir):
                print(f"Processando fotos de {person_name}...")
                
                # Processar cada foto da pessoa
                for filename in os.listdir(person_dir):
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                        image_path = os.path.join(person_dir, filename)
                        
                        try:
                            # Carregar e codificar a imagem
                            image = face_recognition.load_image_file(image_path)
                            face_encodings = face_recognition.face_encodings(image)
                            
                            if len(face_encodings) > 0:
                                # Usar a primeira codificação encontrada
                                self.known_face_encodings.append(face_encodings[0])
                                self.known_face_names.append(person_name)
                            else:
                                print(f"Nenhuma face encontrada em {filename}")
                                
                        except Exception as e:
                            print(f"Erro ao processar {filename}: {e}")
        
        if len(self.known_face_encodings) == 0:
            raise Exception("Nenhuma face válida encontrada para treinamento")
        
        # Salvar modelo treinado
        model_data = {
            'encodings': self.known_face_encodings,
            'names': self.known_face_names
        }
        
        with open(self.model_file, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Modelo treinado com sucesso! {len(self.known_face_encodings)} faces de {len(set(self.known_face_names))} pessoas")
    
    def load_model(self):
        """
        Carrega o modelo treinado
        """
        if os.path.exists(self.model_file):
            with open(self.model_file, 'rb') as f:
                model_data = pickle.load(f)
                self.known_face_encodings = model_data['encodings']
                self.known_face_names = model_data['names']
            print(f"Modelo carregado: {len(self.known_face_encodings)} faces conhecidas")
            return True
        else:
            print("Modelo não encontrado. Treine o modelo primeiro.")
            return False
    
    def recognize_faces(self, frame):
        """
        Reconhece faces em um frame
        """
        if len(self.known_face_encodings) == 0:
            return frame
        
        # Redimensionar frame para acelerar processamento
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Encontrar faces e codificações
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        
        face_names = []
        for face_encoding in face_encodings:
            # Comparar com faces conhecidas
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Desconhecido"
            
            # Usar a face conhecida com menor distância
            face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index] and face_distances[best_match_index] < 0.6:
                    name = self.known_face_names[best_match_index]
            
            face_names.append(name)
        
        # Desenhar resultados
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Escalar de volta para o tamanho original
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4
            
            # Escolher cores baseadas no nome - mais suaves e legíveis
            if name != "Desconhecido":
                # Pessoa conhecida - azul suave
                border_color = (100, 150, 255)  # Azul mais suave
                label_color = (50, 100, 200)    # Azul escuro para fundo
                text_color = (255, 255, 255)    # Branco para texto
            else:
                # Pessoa desconhecida - vermelho suave
                border_color = (100, 100, 255)  # Vermelho mais suave
                label_color = (50, 50, 150)     # Vermelho escuro para fundo
                text_color = (255, 255, 255)    # Branco para texto
            
            # Desenhar retângulo com borda mais grossa e suave
            cv2.rectangle(frame, (left, top), (right, bottom), border_color, 3)
            
            # Desenhar label com fundo mais escuro
            label_height = 40
            cv2.rectangle(frame, (left, bottom - label_height), (right, bottom), label_color, cv2.FILLED)
            
            # Adicionar borda ao label para melhor contraste
            cv2.rectangle(frame, (left, bottom - label_height), (right, bottom), border_color, 2)
            
            # Desenhar texto com fonte maior e mais legível
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.7
            thickness = 2
            
            # Calcular posição centralizada do texto
            text_size = cv2.getTextSize(name, font, font_scale, thickness)[0]
            text_x = left + (right - left - text_size[0]) // 2
            text_y = bottom - 10
            
            # Adicionar sombra ao texto para melhor legibilidade
            cv2.putText(frame, name, (text_x + 1, text_y + 1), font, font_scale, (0, 0, 0), thickness + 1)
            cv2.putText(frame, name, (text_x, text_y), font, font_scale, text_color, thickness)
        
        return frame
    
    def start_recognition(self):
        """
        Inicia reconhecimento em tempo real
        """
        if not self.load_model():
            return
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("Não foi possível abrir a webcam")
        
        self.is_recording = True
        print("Reconhecimento iniciado. Pressione 'q' para sair.")
        
        while self.is_recording:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Reconhecer faces
            frame = self.recognize_faces(frame)
            
            # Mostrar frame
            cv2.imshow('Reconhecimento Facial', frame)
            
            # Verificar tecla de saída
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.stop_recognition()
    
    def stop_recognition(self):
        """
        Para o reconhecimento
        """
        self.is_recording = False
        if self.cap:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        print("Reconhecimento finalizado.")

class FaceRecognitionGUI:
    def __init__(self):
        self.system = FaceRecognitionSystem()
        self.root = tk.Tk()
        self.root.title("Sistema de Reconhecimento Facial")
        self.root.geometry("500x400")
        self.recognition_running = False  # Flag para controlar execução
        
        self.setup_gui()
    
    def setup_gui(self):
        """
        Configura a interface gráfica
        """
        # Título
        title_label = tk.Label(self.root, text="Sistema de Reconhecimento Facial", 
                              font=("Arial", 16, "bold"))
        title_label.pack(pady=20)
        
        # Frame para coleta de dados
        collect_frame = tk.LabelFrame(self.root, text="Coleta de Dados de Treinamento", 
                                     font=("Arial", 12, "bold"))
        collect_frame.pack(pady=10, padx=20, fill="x")
        
        tk.Label(collect_frame, text="Nome da pessoa:").pack(pady=5)
        self.name_entry = tk.Entry(collect_frame, width=30)
        self.name_entry.pack(pady=5)
        
        tk.Label(collect_frame, text="Número de fotos:").pack(pady=5)
        self.photos_entry = tk.Entry(collect_frame, width=10)
        self.photos_entry.insert(0, "20")
        self.photos_entry.pack(pady=5)
        
        collect_btn = tk.Button(collect_frame, text="Coletar Fotos", 
                               command=self.collect_data, bg="lightblue")
        collect_btn.pack(pady=10)
        
        # Frame para treinamento
        train_frame = tk.LabelFrame(self.root, text="Treinamento do Modelo", 
                                   font=("Arial", 12, "bold"))
        train_frame.pack(pady=10, padx=20, fill="x")
        
        train_btn = tk.Button(train_frame, text="Treinar Modelo", 
                             command=self.train_model, bg="lightgreen")
        train_btn.pack(pady=10)
        
        # Frame para reconhecimento
        recog_frame = tk.LabelFrame(self.root, text="Reconhecimento", 
                                   font=("Arial", 12, "bold"))
        recog_frame.pack(pady=10, padx=20, fill="x")
        
        # Botões de reconhecimento
        recog_btn = tk.Button(recog_frame, text="Iniciar Reconhecimento", 
                             command=self.start_recognition, bg="lightcoral")
        recog_btn.pack(pady=5)
        
        stop_btn = tk.Button(recog_frame, text="Parar Reconhecimento", 
                            command=self.stop_recognition, bg="lightgray")
        stop_btn.pack(pady=5)
        
        # Status
        self.status_label = tk.Label(self.root, text="Pronto para usar", 
                                    font=("Arial", 10), fg="blue")
        self.status_label.pack(pady=20)
    
    def collect_data(self):
        """
        Inicia coleta de dados em thread separada
        """
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Erro", "Digite o nome da pessoa")
            return
        
        try:
            num_photos = int(self.photos_entry.get())
        except ValueError:
            messagebox.showerror("Erro", "Número de fotos deve ser um número inteiro")
            return
        
        def collect_thread():
            try:
                self.status_label.config(text=f"Coletando fotos para {name}...", fg="orange")
                self.system.collect_training_data(name, num_photos)
                self.status_label.config(text=f"Coleta concluída para {name}", fg="green")
            except Exception as e:
                self.status_label.config(text=f"Erro na coleta: {str(e)}", fg="red")
                messagebox.showerror("Erro", str(e))
        
        threading.Thread(target=collect_thread, daemon=True).start()
    
    def train_model(self):
        """
        Inicia treinamento em thread separada
        """
        def train_thread():
            try:
                self.status_label.config(text="Treinando modelo...", fg="orange")
                self.system.train_model()
                self.status_label.config(text="Modelo treinado com sucesso!", fg="green")
                messagebox.showinfo("Sucesso", "Modelo treinado com sucesso!")
            except Exception as e:
                self.status_label.config(text=f"Erro no treinamento: {str(e)}", fg="red")
                messagebox.showerror("Erro", str(e))
        
        threading.Thread(target=train_thread, daemon=True).start()
    
    def start_recognition(self):
        """
        Inicia reconhecimento em thread separada
        """
        if self.recognition_running:
            messagebox.showwarning("Aviso", "Reconhecimento já está em execução!")
            return
        
        def recognition_thread():
            try:
                self.recognition_running = True
                self.status_label.config(text="Iniciando reconhecimento...", fg="orange")
                self.system.start_recognition()
                self.status_label.config(text="Reconhecimento finalizado", fg="blue")
            except Exception as e:
                self.status_label.config(text=f"Erro no reconhecimento: {str(e)}", fg="red")
                messagebox.showerror("Erro", str(e))
            finally:
                self.recognition_running = False
        
        threading.Thread(target=recognition_thread, daemon=True).start()
    
    def stop_recognition(self):
        """
        Para o reconhecimento via interface
        """
        if not self.recognition_running:
            messagebox.showinfo("Info", "Nenhum reconhecimento em execução.")
            return
        
        self.system.stop_recognition()
        self.recognition_running = False
        self.status_label.config(text="Reconhecimento parado pelo usuário", fg="orange")
    
    def run(self):
        """
        Executa a interface gráfica
        """
        self.root.mainloop()

if __name__ == "__main__":
    # Verificar se deve usar interface gráfica ou linha de comando
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--gui":
        # Usar interface gráfica
        app = FaceRecognitionGUI()
        app.run()
    else:
        # Usar linha de comando
        system = FaceRecognitionSystem()
        
        print("=== Sistema de Reconhecimento Facial ===")
        print("1. Coletar dados de treinamento")
        print("2. Treinar modelo")
        print("3. Iniciar reconhecimento")
        print("4. Sair")
        
        while True:
            choice = input("\nEscolha uma opção (1-4): ")
            
            if choice == "1":
                name = input("Digite o nome da pessoa: ")
                try:
                    num_photos = int(input("Número de fotos (padrão 20): ") or "20")
                    system.collect_training_data(name, num_photos)
                except ValueError:
                    print("Número inválido")
            
            elif choice == "2":
                try:
                    system.train_model()
                except Exception as e:
                    print(f"Erro: {e}")
            
            elif choice == "3":
                try:
                    system.start_recognition()
                except Exception as e:
                    print(f"Erro: {e}")
            
            elif choice == "4":
                break
            
            else:
                print("Opção inválida")
