#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>
#include <stdint.h>

int main() {
    int file;
    char *filename = "/dev/i2c-4"; // 注意这里使用的是 i2c-4
    int addr = 0x68; // MPU6050 的 I2C 地址

    // 1. 打开 I2C 总线
    if ((file = open(filename, O_RDWR)) < 0) {
        perror("打开 I2C 总线失败");
        return 1;
    }

    // 2. 指定从设备地址
    if (ioctl(file, I2C_SLAVE, addr) < 0) {
        perror("获取总线访问权限失败");
        return 1;
    }

    // 3. 唤醒 MPU6050 (解除休眠状态)
    // 寄存器 0x6B 是电源管理寄存器，写入 0x00 即可唤醒
    uint8_t buf[2];
    buf[0] = 0x6B;
    buf[1] = 0x00;
    if (write(file, buf, 2) != 2) {
        perror("写入唤醒指令失败");
        return 1;
    }

    printf("MPU6050 唤醒成功，开始读取原始数据...\n");

    // 4. 循环读取数据
    while (1) {
        // 告诉 MPU6050 我们要从 0x3B (加速度 X 轴高位寄存器) 开始读
        uint8_t reg = 0x3B;
        if (write(file, &reg, 1) != 1) continue;

        // 连续读取 14 个字节的数据
        // (Accel X,Y,Z = 6 bytes, 温度 = 2 bytes, Gyro X,Y,Z = 6 bytes)
        uint8_t data[14];
        if (read(file, data, 14) == 14) {
            // MPU6050 的数据是 16 位的，分为高 8 位和低 8 位，需要进行移位拼接
            int16_t accel_x = (data[0] << 8) | data[1];
            int16_t accel_y = (data[2] << 8) | data[3];
            int16_t accel_z = (data[4] << 8) | data[5];
            
            int16_t gyro_x = (data[8] << 8) | data[9];
            int16_t gyro_y = (data[10] << 8) | data[11];
            int16_t gyro_z = (data[12] << 8) | data[13];

            printf("加速度: X=%6d Y=%6d Z=%6d | 陀螺仪: X=%6d Y=%6d Z=%6d\n", 
                   accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z);
        }
        
        // 延时 200ms 以便于观察控制台输出
        usleep(200000); 
    }

    close(file);
    return 0;
}
