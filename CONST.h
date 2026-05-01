#pragma once


namespace CONST{

//constexpr prolly isnt necessary but I think its more correct.
//constexpr means it has to be const at compile time which all of these should be
constexpr double G = 9.80665; //m/s^2
constexpr double Gu=6.67430e-11; //m^3 kg^-1 s^-2
constexpr double M_EARTH = 5.972e+24; //mass in kg
constexpr double R_EARTH = 6371000; //avg radius m
constexpr double R_AIR= 287.058; // made upunit 
constexpr double GAMMA_AIR = 1.4;
constexpr double OMEGA_EARTH= 7.292115e-5;

constexpr double DEG_2_RAD = M_PI / 180.0;
constexpr double RAD_2_DEG = 180.0 / M_PI;

};


