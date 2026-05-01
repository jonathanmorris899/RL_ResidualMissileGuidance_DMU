#pragma once
#include <Eigen/Dense>
#include <iostream>

struct State{
    Eigen::Vector3d pos; //position
    Eigen::Vector3d vel;    //velocity
    Eigen::Quaterniond quat; //quaternion
    Eigen::Vector3d omega; //angular velo
    double mass;

    //Constructor
    State(){
        pos = Eigen::Vector3d::Zero();
        vel = Eigen::Vector3d::Zero();
        quat = Eigen::Quaterniond::Identity();
        omega = Eigen::Vector3d::Zero();
        mass = 0;

    }

    //overload sate addition
    State operator+(const State& other) const {
        State res;
        res.pos = pos + other.pos;
        res.vel = vel + other.vel;
        res.omega= omega + other.omega;
        res.mass = mass + other.mass;
        res.quat.coeffs() = quat.coeffs() + other.quat.coeffs();
        return res;
    }
    // overload state scalar mult
    State operator*(double scalar) const{
        State res;
        res.pos = pos * scalar;
        res.vel = vel * scalar;
        res.quat.coeffs() = quat.coeffs() * scalar;
        res.omega = omega * scalar;
        res.mass = mass*scalar;
        return res;
    }
};