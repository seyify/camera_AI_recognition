import os
import cv2
import face_recognition
import time

#intergrated AI CNN
class VideoCamera(object):
   def __init__(self):
       self.video = cv2.VideoCapture(0)
      
       # 해상도를 640x480으로 설정
       self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
       self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
      
       self.known_face_encodings = []
       self.known_face_names = []


       for file_name in os.listdir('knowns'):
           if file_name.endswith(('jpg', 'jpeg', 'png')):
               image = face_recognition.load_image_file(f'knowns/{file_name}')
               encoding = face_recognition.face_encodings(image)[0]
               self.known_face_encodings.append(encoding)
               self.known_face_names.append(os.path.splitext(file_name)[0])


       self.face_distance_threshold = 0.6
      
       # 프레임 건너뛰기 설정 (매 5번째 프레임마다 얼굴 인식 수행)
       self.frame_skip = 5
       self.frame_count = 0


   def __del__(self):
       self.video.release()


   def get_frame(self):
       ret, frame = self.video.read()

       # 프레임마다 얼굴 인식하지 않고, 매 self.frame_skip 프레임마다 인식
       if self.frame_count % self.frame_skip == 0:
           self.face_locations = face_recognition.face_locations(frame)
           self.face_encodings = face_recognition.face_encodings(frame, self.face_locations)
           self.face_names = []


           for face_encoding in self.face_encodings:
               face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
               best_match_index = face_distances.argmin()


               name = "Unknown"
               if face_distances[best_match_index] < self.face_distance_threshold:
                   name = self.known_face_names[best_match_index]


               self.face_names.append(name)
      
       self.frame_count += 1
       #self.frame_count = self.frame_count + 1

       # 얼굴 위치에 박스와 이름 표시
       for (top, right, bottom, left), name in zip(self.face_locations, self.face_names):
           cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
           cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
           font = cv2.FONT_HERSHEY_DUPLEX
           cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)


       return frame


if __name__ == "__main__":
   camera = VideoCamera()
   # 초당 프레임 수 설정
   fps = 15
   delay = 1.0 / fps

   while True:
       start_time = time.time()
       frame = camera.get_frame()
       cv2.imshow('Video', frame)

       # 프레임 속도 제한
       time_elapsed = time.time() - start_time
       if time_elapsed < delay:
           time.sleep(delay - time_elapsed)

       # 'q' 키를 누르면 종료
       if cv2.waitKey(1) & 0xFF == ord('q'):
           break


   cv2.destroyAllWindows()
