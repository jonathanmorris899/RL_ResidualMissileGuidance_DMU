#pragma once

#include <Eigen/Dense>
#include "State.h"
#include "CONST.h"
#include <utility>


class Vehicle{
public:
    double gravity;
    double CD0;
    double m0;
    double Aref;
    double g_limit;
    double k1;
    double CL_max;
public:
    Vehicle(){
        gravity = CONST::G;
        CD0=0;
        m0=1;
        Aref=1;
        g_limit=0;
        k1=0;
        CL_max=5.0;
    }


};