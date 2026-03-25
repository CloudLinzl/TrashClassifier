import cv2
import argparse
import data
import os
import time
import video_play
import detect

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='垃圾分类系统参数解析')
    parser.add_argument('--model', type=str, default='trash_v7.rknn', help='模型路径，支持 .pt 或 .rknn 文件')
    parser.add_argument('--camera', type=int, default=0, help='摄像头 ID')
    parser.add_argument('--port', type=str, default='/dev/ttyS3', help='串口端口')
    parser.add_argument('--baud', type=int, default=9600, help='串口波特率')
    parser.add_argument('--video', type=str, default='1.mp4', help='视频路径')

    args = parser.parse_args()

    # 检查文件是否存在
    if not os.path.exists(args.model):
        print(f"错误：模型文件不存在: {args.model}")
        exit(1)
    if not os.path.exists(args.video):
        print(f"错误：视频文件不存在: {args.video}")
        exit(1)
    
    # 创建OpenCV窗口
    window_name = "垃圾分类系统"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    try:
        detecter = detect.Detecter(args.model, args.camera, args.port, args.baud)
        player = video_play.VideoPlayer(args.video)       
        print("垃圾分类系统启动成功，按 'q' 或 ESC 退出")

        # 等待第一帧可用
        print("等待视频帧...")
        start_time = time.time()
        while not player.is_frame_available():
            if time.time() - start_time > 10:  # 10秒超时
                print("错误：无法获取视频帧，请检查视频文件")
                exit(1)
            time.sleep(0.1)
        print("视频帧就绪")


        # 主循环 - 专注于视频播放和UI响应
        while True:
            frame = player.get_frame()
            if frame is not None:
                cv2.imshow(window_name, frame)
                
            # 处理检测结果的显示（非阻塞）
            detecter.detect()
            
            # 处理按键事件（立即响应）
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' 或 ESC
                break

    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 清理资源
        print("正在清理资源...")
        if 'detecter' in locals():
            detecter.release()
        if 'player' in locals():
            player.release()
        cv2.destroyAllWindows()
        print("程序退出完成")