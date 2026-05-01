#pragma once
#include <Eigen/Dense>
#include <iostream>
#include "State.h"
#include <functional>
namespace Integrator{

using dX=std::function<State(double,const State&)>;
//this is just a generic rk4 integrator. It can really integrate any function defined by x'=f(x,t)
//some limitations in terms of the accuracy of an RK4 but yeah.
//for any simulation we use a lambda function to 'convert' from this simple f(t,x)
//to an EOM defined as (t,x,Vehicle) (as of 11/15) it will need more inptus later
State rk4(const State& x, double dt, double t, dX f){

State k1=f(t,x);
State k2=f(t+dt/2.0,x+k1*0.5*dt);
State k3=f(t+dt/2.0,x+k2*0.5*dt);
State k4=f(t+dt,x+k3*dt);

State xn= x+ (k1 + k2*2.0+k3*2.0+k4)*dt*(1/6.0);
xn.quat.normalize();
return xn;
}



};


