#include "rosbot_control/rosbot_class.h"
#include <ros/ros.h>

using namespace std;

int main(int argc, char **argv) {
  ros::init(argc, argv, "rosbot_node");

  RosbotClass rosbot;
  list<float> coordinate_1[3];
  coordinate_1[0] = rosbot.get_position(1);
  coordinate_1[1] = rosbot.get_position(2);
  coordinate_1[2] = rosbot.get_position(3);
  ROS_INFO("(%f, %f, %f)", coordinate_1[0], coordinate_1[1], coordinate_1[2]);
  rosbot.move();
  list<float> coordinate_2[3];
  coordinate_2[0] = rosbot.get_position(1);
  coordinate_2[1] = rosbot.get_position(2);
  coordinate_2[2] = rosbot.get_position(3);

  ROS_INFO("(%f, %f, %f)", coordinate_2[0], coordinate_2[1], coordinate_2[2]);
  return 0;
}