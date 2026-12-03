# E2E 자율주행 - 시뮬레이션 환경

## 초기 환경설정
```
git clone https://github.com/SKKUAutoLab/E2E-Autonomous-Driving-Course.git
cd ~/E2E-Autonomous-Driving-Course
sh install.sh
source ~/.bashrc
```


## 초기 환경설정
```
cd ~/E2E-Autonomous-Driving-Course
export AMENT_PREFIX_PATH=''
export CMAKE_PREFIX_PATH=''
source /opt/ros/humble/setup.bash
rosdep install -i --from-path src --rosdistro humble -y
```


## 패키지 빌드
```
cd ~/E2E-Autonomous-Driving-Course
source /opt/ros/humble/setup.bash
colcon build --packages-select interfaces_pkg --allow-overriding interfaces_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select camera_perception_pkg --allow-overriding camera_perception_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select decision_making_pkg --allow-overriding decision_making_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select debug_pkg --allow-overriding debug_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select simulation_pkg --allow-overriding simulation_pkg
source install/local_setup.bash

colcon build --symlink-install --packages-select e2e_pkg --allow-overriding e2e_pkg
source install/local_setup.bash
```


## 시뮬레이터 실행
```
sudo killall -9 gazebo gzserver gzclient; gazebo ./src/simulation_pkg/worlds/track.world --verbose -s libgazebo_ros_factory.so
```
### YOLO 자율주행
```
cd ~/E2E-Autonomous-Driving-Course
sudo killall -9 gazebo gzserver gzclient; ros2 launch simulation_pkg driving_sim.launch.py
```

### E2E 자율주행
```
cd ~/E2E-Autonomous-Driving-Course
sudo killall -9 gazebo gzserver gzclient; ros2 launch simulation_pkg e2e_sim.launch.py
```
