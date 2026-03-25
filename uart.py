import serial
import time

class COM:
    def __init__(self, port='/dev/ttyS3', baud=9600):
        self.open_com = serial.Serial(
            port,
            baud,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS
        )

    def close(self):
        if self.open_com and self.open_com.isOpen():
            self.open_com.close()

    def send(self,data):
        if self.open_com and self.open_com.isOpen():
            data_with_newline = data + '\n'
            self.open_com.write(data_with_newline.encode('UTF-8'))
            print(f"Send Message: {data_with_newline}")
            time.sleep(1)

    def get_data(self, timeout = 5):
        start_time = time.time()
        
        while (time.time() - start_time < timeout):
            if self.open_com.inWaiting() > 0:
                message = self.open_com.read(1).decode('UTF-8')
                print(f'Receive Message: {message}')
                return message
        return 'f' #TODO: 更改f