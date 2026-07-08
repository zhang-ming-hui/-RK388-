#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>
#include <stdint.h>
#include <math.h>

// 跌倒检测算法阈值定义
#define THRESHOLD_FREEFALL 0.4  // 失重阈值 (g)
#define THRESHOLD_IMPACT   2.5  // 撞击阈值 (g)
#define GYRO_STILL_LIMIT   20.0 // 静止时的陀螺仪波动阈值 (度/秒)

int main() {
    int file;
    char *filename = "/dev/i2c-4"; // 对应 RK3588 的 I2C4 总线
    int addr = 0x68;               // MPU-6050 默认 I2C 地址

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

    // 3. 初始唤醒 MPU6050 (解除休眠模式)
    uint8_t buf[2];
    buf[0] = 0x6B; // 寄存器 0x6B: 电源管理 1
    buf[1] = 0x00; // 写入 0x00 唤醒设备
    if (write(file, buf, 2) != 2) {
        perror("初始写入唤醒指令失败，请检查硬件连接");
        return 1;
    }

    printf("MPU-6050 初始化成功！开始运行增强版跌倒检测算法...\n");

    // 状态机变量初始化
    int fall_state = 0;
    int time_counter = 0;

    // 4. 循环采样与检测
    while (1) {
        // 设置读取起始寄存器 (0x3B: ACCEL_XOUT_H)
        uint8_t reg = 0x3B;
        
        // 【硬件保护层 1】检测总线是否物理断开
        if (write(file, &reg, 1) != 1) {
            printf("⚠️ I2C 通信中断！请检查杜邦线连接...\n");
            usleep(500000); // 延时 500ms 防止终端刷屏死机
            continue;       // 跳过本次循环，不断重试直到线缆恢复
        }

        // 连续读取 14 个字节 (加速度 6 字节 + 温度 2 字节 + 陀螺仪 6 字节)
        uint8_t data[14];
        if (read(file, data, 14) == 14) {
            // 将高低字节合并为 16 位有符号整数
            int16_t accel_x = (data[0] << 8) | data[1];
            int16_t accel_y = (data[2] << 8) | data[3];
            int16_t accel_z = (data[4] << 8) | data[5];
            
            int16_t gyro_x = (data[8] << 8) | data[9];
            int16_t gyro_y = (data[10] << 8) | data[11];
            int16_t gyro_z = (data[12] << 8) | data[13];

            // 转换为物理单位: 加速度 (g), 陀螺仪 (度/秒)
            // 默认量程配置: 加速度 ±2g (16384 LSB/g), 陀螺仪 ±250°/s (131 LSB/°/s)
            float ax = accel_x / 16384.0;
            float ay = accel_y / 16384.0;
            float az = accel_z / 16384.0;
            
            float gx = gyro_x / 131.0;
            float gy = gyro_y / 131.0;
            float gz = gyro_z / 131.0;

            // 计算空间合加速度 SVM
            float svm = sqrt(ax*ax + ay*ay + az*az);

            // 【硬件保护层 2】检测传感器是否经历断电重启并卡在休眠模式
            if (svm < 0.05) {
                printf("🔄 传感器数据异常 (SVM≈0.00g)，可能经历掉电复位，正在尝试重新唤醒...\n");
                
                // 重新发送唤醒指令
                uint8_t wakeup_buf[2] = {0x6B, 0x00};
                write(file, wakeup_buf, 2);
                
                usleep(200000); // 留出 200ms 让芯片内部 ADC 重新稳定
                continue;       // 跳过这个无效的 0.00g 数据，进入下一轮
            }

            // 【算法层】跌倒检测状态机
            switch(fall_state) {
                case 0: // 状态 0: 正常监测，等待失重特征
                    if (svm < THRESHOLD_FREEFALL) {
                        fall_state = 1;
                        time_counter = 0;
                        printf("[状态 1] ⚠️ 检测到失重特征 (SVM: %.2fg)\n", svm);
                    }
                    break;
                    
                case 1: // 状态 1: 失重后，等待撞击特征
                    time_counter++;
                    if (svm > THRESHOLD_IMPACT) {
                        fall_state = 2;
                        time_counter = 0;
                        printf("[状态 2] 💥 检测到猛烈撞击 (SVM: %.2fg)\n", svm);
                    } else if (time_counter > 10) { 
                        // 超过 1 秒 (10 * 100ms) 未发生撞击，判定为普通跳跃/下蹲，状态重置
                        fall_state = 0;
                        printf("[重置] 未检测到撞击，恢复正常监测。\n");
                    }
                    break;
                    
                case 2: // 状态 2: 撞击后，观察是否进入倒地不起的静止状态
                    time_counter++;
                    // 撞击后观察期设置为 2 秒 (20 * 100ms)
                    if (time_counter > 20) { 
                        // 判断静止条件：角速度波动极小
                        if (fabs(gx) < GYRO_STILL_LIMIT && fabs(gy) < GYRO_STILL_LIMIT && fabs(gz) < GYRO_STILL_LIMIT) {
                            printf("\n🚨🚨🚨 严重警报：确认发生跌倒！🚨🚨🚨\n\n");
                            
                            // --------------------------------------------------
                            // TO-DO: 此处可接入 RK3588 的外部联动代码
                            // 例如：拉高 GPIO 触发蜂鸣器、启动摄像头录像、发送求救网络包
                            // --------------------------------------------------
                            
                            fall_state = 0; // 报警后重置系统
                            sleep(2);       // 强制冷却 2 秒防止因为人员还未起身导致重复刷屏报警
                        } else {
                            printf("[重置] 撞击后仍在活动，判定为假摔或已恢复。\n");
                            fall_state = 0;
                        }
                    }
                    break;
            }
        }
        
        // 延时 100 毫秒 (10Hz 采样率)
        usleep(100000); 
    }

    close(file);
    return 0;
}