Machine learning is everywhere these days, from how google assistant answers you, to how youtube recommends a video it thinks you'd like to watch. From note-taking software to medical diagnosis. Instagram uses it to choose what posts to show you first. As I said, everywhere. I don't know why, but it always intimidated me. How can a machine learn? Like "learn" learn, and not just memorize everything bit by bit as a hard drive does and follow the hard-coded instructions like a CPU does.  
But you know what? When I finally exposed myself to it, I found the idea of a machine, learning, really simplistic in its essence.

*"Machine Learning"* is an umbrella term, a tree with sprawling branches of different algorithms, and neural networks are one of them, a very important one I might add. Designed to mimic the way the human brain processes information. It does this by simulating the behavior of the neurons, which are the building blocks of the brain.  

Let's dive deeper into the world of neural networks. 

## What makes a Neural Network tick?

<p align="center">
<img src="https://i.imgur.com/XvGNrA1.png" width=85% height=85%/>
</p>

Neural networks are function approximators. Just like a mathematical function, they takes in an input, does some calculations on it, and output the result.   
  On some level, our brain does the same thing. It takes pressure waves as input and spits out the perception of sound. Electromagnetic radiation goes in, an image comes out. So in a sense, the brain is a very competent and precise function approximator too!  
This is where the term *"Neural Network"* comes in. I'll just leave it at that before I romanticize this notion even more.  

A more technical definition is, a basic neural network is composed of multiple layers of interconnected nodes called "neurons", where each layer is fully connected to the next, i.e. each neuron in one layer is connected with every neuron in the next layer. So each neuron in a layer receives inputs from neurons in the previous layer, performs a simple calculation on that input, and passes the result (its output) to the next layer. By flowing the input data through many layers with multiple neurons, a neural network can learn to recognize complex patterns and make predictions or decisions based on that data.
<p>
<img align="left" src="https://i.imgur.com/OmfVm0u.png" width=50% height=50%/>
<p>

You can see in the figure to the left, there's an input layer with some neurons, connected to the neurons in the first hidden layer (they're called hidden layers because their internal structure is not visible when we examine the neural network), that first hidden layer itself is connected to the neurons of the second hidden layer. And finally, the second hidden layer is connected to the output layer.  

The lines are the connections and the thickness of the line shows the weight or importance of the connection. 

> These visualizations of neural networks are there just as a device, to be able to understand and think about them. In actual code, all these relationships, the connections (weights), and neurons are just numerical values, represented as a Tensor (n-dimensional array).  

Except for the input layer, each layer also has an activation function (not visualized in the figure), which takes in the relevant variables (like weights and the activation of the neurons in the previous layer), and causes the neurons to be more or less active. The more active a neuron is, the bigger its output to the next layer, and that helps the network make some decisions rather than others from the output space. 

#### What does the activation of a neuron means?    
Let's take a simple example, let's say we have a neural network that is trained to classify whether an image of the face of a coin is showing heads or tails. Now let's input an image showing heads. When the image data reaches the hidden layers, the neurons that learned the patterns in the image of heads get stimulated by the data and light up (more active), and neurons that learned the patterns of the tails quiet down (less active). These activations flow through all the hidden layers. Once it reaches the output layer (which has two neurons, one for heads and one for tails), the neuron that outputs heads is active and the tails one is inactive. Finally, the network will output heads. This is how the activation of neurons helps a neural network make predictions.

> To be more precise, the learned values of weights (connections) affect the activation function, which outputs a value, that is the activation of the neuron.  

I know that was a trivial example, but to get an intuitive sense of what happens inside the network when input is given, and what the activation of a neuron means, I think it did the job just fine.

I talked a lot about *the activation of neurons*, but now let's see how to calculate it mathematically.  
> If you find something a little confusing below, don't worry, I'm right there with you. I too was confused. Just skim past it and come back later. I bet you won't find it as confusing the second time.

Here to the right, we have a simple network with an input layer, a hidden layer, and an output layer with one neuron each.  We're going to write the expression to calculate the activation of the output neuron.  
let's denote,
<img align="right" src="https://i.imgur.com/49vVwhe.png" width=45% height=45%/>
   - *Weights* by '**$w$**'.  
   - *Bias* by '**$b$**' (this is another variable  
    a neuron has that helps it learn).  
   - *Activation of the neuron* with '**$a$**'.  
   - And the *activation function* by '**$\sigma$**' (greek letter sigma).  

Activation of the output neuron ( **$a^{out}$**, subscript denotes the layer, $out$ for output layer and $h$ for hidden layer. ) -
**$$a^{out}=\sigma\left(w^{out}a^{h}+b^{out}\right)$$**

We can further generalize the expression to calculate the activations of neurons of the whole layer ( **$l$**, I'm using the vector notation to avoid confusing indices as subscripts. ).

- Activation of the neurons in the layer ( **$a^l$** ) -

**$$a^{\ l}\ =\ \sigma\left(\sum_{ }^{ }w^{\ l}\ a^{\ l-1}+b^{\ l}\right)$$**
<p>
<img align="left" src="https://i.imgur.com/YJremM5.png" width=50% height=50%/>
</p>

As you can see, the activation of a neuron in layer ( $l$ ) is the weighted sum of all activations in the previous layer ( $l-1$ ) plus the bias term, passed through an activation function that normalizes it, i.e. squeeze it down to a range between 0 and 1 or -1 and 1, depending upon what activation function we use. This is done so that the output doesn't get out of control due to all the summed-up multiplications.

The activation of a neuron is a juggling act between the activations of neurons in the previous layer, the weights connecting them, and the bias of the neuron.  
This also means that the activation of a neuron is dependent upon the activations of all neurons in the previous layer. The output is dependent upon the activation of the last hidden layer, and its activation is dependent upon the second last layer, and so on.  

While training the network, neurons that are active together often, form a microcosm of connections (the value of the weights of the connections between them increases). The saying, "Neurons that fire together, wire together.", for the biological neurons applies here too. 

And *Learning* is remembering the patterns of those connections relative to the input data while training so that when the network encounters some input that resembles the learned patterns, it can make predictions based on the neuronal activations.

> This is how you and I learn too. As a kid when we saw some color, we heard someone say "Red", and our brain did the necessary changes to the neural circuit's activation patterns, and now we know what "Red" means.  
This is how you're learning right now, but I digress.  

So we input some data into a neural network, which stimulates relevant neurons, they become active and output the prediction. If the network is trained on a dataset similar to or related to the input, that prediction is meaningful to us.

#### But what does it mean to train a neural network?    
Well, we train a neural network to find the particular values of the variables, so that its predictions result in something of significance to us.  

**And how do we do that?**  
In our dataset, we've got two things, the data (eg. images of cats) and the labels (color of the cats). The labels are the desired output we want from the network, they're the ground truth. When we input a piece of data and label from the dataset, the network outputs a prediction, a function then compares the label to the prediction, and tells the network how to change its weights and biases so that the prediction gets closer to the actual label. We call it the Cost or Loss function. The closer the output of the loss function is to zero, the closer the predictions are to the labels.  
Let's explore the training of a neural network.

### • Gradient Descent

<p>
<img align="right" src="https://user-images.githubusercontent.com/74816223/207776057-b5fddc2b-535b-4962-9bae-548c69cf21ed.gif" width=40% height=40%/>
</p>

Think of the loss function as a mountain range, and you as a hiker traveling through it. You want to reach the lowest point of a valley, so you follow the steepest downhill path, the path that will take you to that point fastest. In the world of neural networks, this is called, *Gradient Descent*.  

While training, the network tries to find the steepest downhill path on the valley of the loss function. In its pursuit, the network has to find the weights, and biases that will take the predictions closer to the labels, because then the output of the loss function will be close to zero. The bottom of the valley is reached. In effect, that'll make the network's predictions better and better as they get closer to the labels.  

This whole job is done by the optimizer, which uses the gradient descent method we just talked about.
To make this computationally efficient, for each epoch (training session) we choose some random points on the mountain range and try to find the valley with the lowest point, i.e. take random batches out of the training data, feed it into the optimizer, to find the lowest point in the loss function, which then helps network change its variables in the right direction.  

This is what optimization of a neural network means, finding the best weights and biases relative to the dataset.

We can boil down the training into two algorithms, forward and backward propagation.

### • Forward-Propagation 

In the forward propagation step, the input data is passed through the network, layer by layer, and the predicted output is produced. This is done by calculating the activation of the first hidden layer, where the activation of the input layer is the data itself. This process is repeated for each subsequent layer, passing the activations forward in the network until the final output is produced.  
Basically, it calculates the activations of the neurons in a layer and passes them to the next layer.

### • Back-Propagation  

Here lies the meat and potatoes of the training of a neural network. In the backward propagation step, the error between the predicted output and the true label is calculated using the loss function (the error is the output of the loss function), and this error is then used to update the weights of the connections and biases of the neurons in the network in a way that reduces the error, i.e. reaching the lowest point of the loss function. This is done through the calculation of the gradient of the loss function, which indicates the direction in which the hiker must go to reach the lowest point in the valley, or in the network's case, the direction in which the weights and biases should be adjusted to minimize the error.  

The gradient of the loss function is calculated by using the multivariable calculus chain rule, which is a can of worms I'm not gonna open here.  

All you need to know is this, the gradient of any function relative to a variable tells us how that function changes (increases or decreases in value) if we nudge that particular variable a little bit to the negative or positive side.  
So when we calculate the gradient of the loss function relative to all the variables in the network, we are trying to know whether to subtract or add some value to those variables, i.e. weights and biases, so that the output of the loss function decreases, and in that process, it is minimized. That's all it does.

But for the aficionados out there, here are the necessary equations used in the back-propagation algorithm to calculate the gradient of the loss function (again, I don't want you to be confused, so if you want to skip, just skip) -

   - Error delta ( $\delta$ ) of loss function relative to the last layer ( $L$ ),
   **$$\delta^{L} = \bigtriangledown_a C\odot\sigma'(z^L)$$**  

   - Error delta ( $\delta$ ) of loss function relative to other layers ( $l$ ),
   **$$\delta^{l} = \Big(\ (\ w^{l+1}\ )^T \delta^{l+1}\ \Big)\odot\sigma'(z^l)$$**  

   - Partial derivative of the Loss function ( $\partial C$ ) relative to the bias of the neuron in the index, $j$, of layer, $l$ ( $\partial b^l_j$ ),
   **$$\frac{\partial C}{\partial b^l_j} = \delta^{l}_j $$**

   - Partial derivative of the Loss function ( $\partial C$ ) relative to the weight of the neuron in the index, $jk$, of layer, $l$ ( $\partial w^l_{jk}$ ),
   **$$\frac{\partial C}{\partial w^l_{jk}} = a^{l-1}_k\ \delta^{l}_j $$**

I know I just threw a lot of cryptic symbols upon you but these equations are the beating heart of any neural network.  
It's like when you first time see a language written that you don't speak, all the symbols seem gibberish, and that's ok. You can always learn that language if you want.

If you really want a deeper sense of the mathematics of neural networks, I highly recommend going through the book, ["Neural Networks and Deep Learning"](http://neuralnetworksanddeeplearning.com/) by Michael Nielsen, and the YouTube series, ["Neural Networks"](https://youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) by 3blue1brown. It's Chef's kiss.

## Coda

Theoretically, these basic neural networks are capable of approximating any function given enough neurons, but due to computing implications, as a problem gets more and more complex, we've to come up with smart and efficient architectures to solve it.

To me, It's beautiful how a neural network can perform complex tasks such as image recognition, natural language processing, and generative art.  
But at the heart of it are just these elegant algorithms, beating.  

All the variables are like ants.  
On their own, they're worth nothing.  
But when they come together, the magic happens.

**And that is what makes a Neural Network tick.**  

I hope you had a great time reading.  
And most importantly, I hope I was able to pull you into the fascinating world of Neural Networks.  