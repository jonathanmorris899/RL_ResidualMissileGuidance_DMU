#pragma once
#include "State.h"
#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include "CONST.h"
namespace Utilities {

State InitialState_Launcher(
    const Eigen::Vector3d& pos,
    const double V0,
    const double QE,
    const double AZ, 
    const double roll,
    const double mass
){
State x0;
x0.pos=pos;
x0.vel=Eigen::Vector3d(V0,0,0);
Eigen::AngleAxisd yaw_angle(AZ,Eigen::Vector3d::UnitZ());
Eigen::AngleAxisd pitch_angle(-QE,Eigen::Vector3d::UnitY());
Eigen::AngleAxisd roll_angle(roll,Eigen::Vector3d::UnitX());
x0.quat=yaw_angle*pitch_angle*roll_angle;
x0.quat.normalize();
x0.omega = Eigen::Vector3d::Zero();
x0.mass=0;
return x0;
}

State InitialState_Launcher_3DOF(
        const Eigen::Vector3d& pos,
        double V0,  // This is the total speed
        double QE_rad,    // Elevation angle (from XY-plane up to Z)
        double AZ_rad, 
        double mass    // Azimuth angle (from X-axis in XY-plane)
    ) {
        State x0;
        x0.pos = pos;
        double Vz = V0* sin(QE_rad);
        double Vxy = V0 * cos(QE_rad); 
        double Vx = Vxy * cos(AZ_rad);
        double Vy = Vxy * sin(AZ_rad);
        x0.vel = Eigen::Vector3d(Vx, Vy, Vz);
        x0.quat = Eigen::Quaterniond::Identity();
        x0.omega = Eigen::Vector3d::Zero();
        x0.mass = mass;
        
        return x0;
    }
Eigen::Matrix3d R_ECEF_2_ENU(double lat_deg, double lon_deg) {
    double lat = lat_deg * CONST::DEG_2_RAD;
    double lon = lon_deg * CONST::DEG_2_RAD;


    Eigen::Matrix3d R;
        R << -sin(lon),           cos(lon),          0,
         -sin(lat)*cos(lon), -sin(lat)*sin(lon), cos(lat),
          cos(lat)*cos(lon),  cos(lat)*sin(lon), sin(lat);
    
    return R;
}
Eigen::Vector3d NED_2_ECFC(double lat_deg, double lon_deg, double speed, double azimuth_deg, double fpa_deg) {

    double az_rad  = azimuth_deg * M_PI / 180.0;
    double fpa_rad = fpa_deg * M_PI / 180.0;

    double vE = speed * cos(fpa_rad) * sin(az_rad); // East
    double vN = speed * cos(fpa_rad) * cos(az_rad); // North
    double vU = speed * sin(fpa_rad);                // Up
    
    Eigen::Vector3d v_enu(vE, vN, vU);

    Eigen::Matrix3d R_e2n = R_ECEF_2_ENU(lat_deg, lon_deg);

    return R_e2n.transpose() * v_enu;
}

Eigen::Vector3d LLA_2_ECFC(double lat_deg, double lon_deg, double alt) {
    double r = CONST::R_EARTH + alt;
    double lat_rad = lat_deg * CONST::DEG_2_RAD;
    double lon_rad = lon_deg * CONST::DEG_2_RAD;

    double x = r * std::cos(lat_rad) * std::cos(lon_rad);
    double y = r * std::cos(lat_rad) * std::sin(lon_rad);
    double z = r * std::sin(lat_rad);

    return Eigen::Vector3d(x, y, z);
}

Eigen::Vector3d ECFC_2_Vel(Eigen::Vector3d pos_ecfc, Eigen::Vector3d vel_ecfc,Eigen::Vector3d vec2rotate_ecfc){
    //def vel frame pos
    Eigen::Vector3d forward= vel_ecfc.normalized();
    Eigen::Vector3d down= -pos_ecfc.normalized();
    Eigen::Vector3d right= forward.cross(down);

    Eigen::Matrix3d R_inertial_to_vel;
    R_inertial_to_vel.row(0) = forward;
    R_inertial_to_vel.row(1) = right;
    R_inertial_to_vel.row(2) = down;

return R_inertial_to_vel * vec2rotate_ecfc;


}

State SetOrbit(double lat_deg, double lon_deg, double altitude, double v0,double az_deg, double fpa_deg, double mass){
    State x0;
    double r =CONST::R_EARTH+altitude;
    double x= r*std::cos(CONST::DEG_2_RAD*lat_deg)*std::cos(CONST::DEG_2_RAD*lon_deg);
    double y= r*std::cos(CONST::DEG_2_RAD*lat_deg)*std::sin(CONST::DEG_2_RAD*lon_deg);
    double z= r*std::sin(CONST::DEG_2_RAD*lat_deg);
    Eigen::Vector3d pos=Eigen::Vector3d(x,y,z);
    x0.pos=pos;
    x0.vel=Utilities::NED_2_ECFC(lat_deg,lon_deg,v0,az_deg,fpa_deg);
    x0.mass=mass;
    x0.quat = Eigen::Quaterniond::Identity();
    return x0;
}

std::array<double,2>  GetRelativeLatLon(double lat1_deg, double lon1_deg, double dist_m, double bearing_deg) {
    double lat1 = lat1_deg * CONST::DEG_2_RAD;
    double lon1 = lon1_deg * CONST::DEG_2_RAD;
    double bearing = bearing_deg * CONST::DEG_2_RAD;
    double d_r = dist_m / CONST::R_EARTH; // Angular distance

    double lat2 = std::asin(std::sin(lat1) * std::cos(d_r) +
                            std::cos(lat1) * std::sin(d_r) * std::cos(bearing));

    double lon2 = lon1 + std::atan2(std::sin(bearing) * std::sin(d_r) * std::cos(lat1),
                                    std::cos(d_r) - std::sin(lat1) * std::sin(lat2));

    // Normalize longitude to -180 to +180
    lon2 = std::fmod(lon2 + 3.0 * M_PI, 2.0 * M_PI) - M_PI;

    std::array<double,2> coords;
    coords[0] = lat2 * CONST::RAD_2_DEG;//lat
    coords[1] = lon2 * CONST::RAD_2_DEG;//lon
    return coords;
}

}
