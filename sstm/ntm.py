from collections import OrderedDict
from torch.nn import functional as F
from torch import nn
import torch


class Encoder(nn.Module):
    
    def __init__(self, input_size, emb_size, output_size, hidden_sizes, activation='softplus', dropout=0.2, label_size=0, n_prior_covars=0):
        super(Encoder, self).__init__()
        self.input_size = input_size
        self.emb_size = emb_size
        self.output_size = output_size
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.label_size = label_size
        self.n_prior_covars = n_prior_covars

        if activation == 'softplus':
            self.activation = nn.Softplus()
        elif activation == 'relu':
            self.activation = nn.ReLU()

        self.input_layer = nn.Linear(emb_size + label_size + n_prior_covars, hidden_sizes[0])

        self.hiddens = nn.Sequential(OrderedDict([
            ('l_{}'.format(i), nn.Sequential(nn.Linear(h_in, h_out), self.activation))
            for i, (h_in, h_out) in enumerate(zip(hidden_sizes[:-1], hidden_sizes[1:]))]))

        self.f_mu = nn.Linear(hidden_sizes[-1], output_size)
        self.f_mu_batchnorm = nn.BatchNorm1d(output_size, affine=False)

        self.f_sigma = nn.Linear(hidden_sizes[-1], output_size)
        self.f_sigma_batchnorm = nn.BatchNorm1d(output_size, affine=False)

        self.dropout_enc = nn.Dropout(p=self.dropout)        

    def forward(self, x, x_bert, labels=None, PC=None):
        """Forward pass."""

        x = x_bert
        if labels is not None:
            labels = labels.unsqueeze(1).to(x_bert.dtype)
            x = torch.cat((x, labels), 1)
        if PC is not None and self.n_prior_covars > 0:
            x = torch.cat((x, PC.to(x.dtype)), 1)

        x = self.input_layer(x)

        x = self.activation(x)
        x = self.hiddens(x)
        x = self.dropout_enc(x)
        mu = self.f_mu_batchnorm(self.f_mu(x))
        log_sigma = self.f_sigma_batchnorm(self.f_sigma(x))

        return mu, log_sigma


        
class Decoder(nn.Module):
    
    def __init__(self, input_size, n_components=10, model_type="prodLDA", hidden_sizes=(100, 100),activation="softplus", dropout=0.2, learn_priors=True, label_size=0, n_prior_covars=0):
        super(Decoder, self).__init__()
        self.input_size = input_size
        self.n_components = n_components
        self.model_type = model_type
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.dropout = dropout
        self.learn_priors = learn_priors
        self.n_prior_covars = n_prior_covars
        self.topic_word_matrix = None
        
        if label_size > 0:
            self.label_classification = nn.Linear(n_components, label_size)

        if n_prior_covars > 0:
            self.prior_covar_weights = nn.Linear(n_prior_covars, n_components, bias=False)
            self.prior_logvar = nn.Parameter(torch.zeros(n_components))

        # init prior parameters
        # \mu_1k = log \alpha_k + 1/K \sum_i log \alpha_i;
        # \alpha = 1 \forall \alpha
        topic_prior_mean = 0.0
        self.prior_mean = torch.tensor([topic_prior_mean] * n_components)
        if torch.cuda.is_available():
            self.prior_mean = self.prior_mean.cuda()
        if self.learn_priors:
            self.prior_mean = nn.Parameter(self.prior_mean)

        # \Sigma_1kk = 1 / \alpha_k (1 - 2/K) + 1/K^2 \sum_i 1 / \alpha_k;
        # \alpha = 1 \forall \alpha
        topic_prior_variance = 1.0 - (1.0 / self.n_components)
        self.prior_variance = torch.tensor([topic_prior_variance] * n_components)
        if torch.cuda.is_available():
            self.prior_variance = self.prior_variance.cuda()
        if self.learn_priors:
            self.prior_variance = nn.Parameter(self.prior_variance)

        self.beta = torch.Tensor(n_components, input_size)
        if torch.cuda.is_available():
            self.beta = self.beta.cuda()
        self.beta = nn.Parameter(self.beta)
        nn.init.xavier_uniform_(self.beta)

        self.beta_batchnorm = nn.BatchNorm1d(input_size, affine=False)

        # dropout on theta
        self.drop_theta = nn.Dropout(p=self.dropout)                            
        
    def forward(self, posterior_mu, posterior_log_sigma, PC=None):
        """Forward pass."""
        # batch_size x n_components
        posterior_sigma = torch.exp(posterior_log_sigma)

        if self.n_prior_covars > 0 and PC is not None:
            prior_mean = self.prior_covar_weights(PC)
            prior_variance = torch.exp(self.prior_logvar).expand_as(posterior_log_sigma)
        else:
            prior_mean = self.prior_mean
            prior_variance = self.prior_variance

        # generate samples from theta
        theta = F.softmax(self.reparameterize(posterior_mu, posterior_log_sigma), dim=1)
        theta = self.drop_theta(theta)

        # prodLDA vs LDA
        if self.model_type == "prodLDA":
            # in: batch_size x input_size x n_components
            word_dist = F.softmax(
                self.beta_batchnorm(torch.matmul(theta, self.beta)), dim=1
            )
            # word_dist: batch_size x input_size
            self.topic_word_matrix = self.beta
        elif self.model_type == "LDA":
            # simplex constrain on Beta
            beta = F.softmax(self.beta_batchnorm(self.beta), dim=1)
            self.topic_word_matrix = beta
            word_dist = torch.matmul(theta, beta)
            # word_dist: batch_size x input_size
        else:
            raise NotImplementedError("Model Type Not Implemented")

        # classify labels        
        estimated_labels = self.label_classification(theta)
            
        output = {
            'prior_mean': prior_mean,
            'prior_variance': prior_variance,
            'posterior_mu': posterior_mu,
            'posterior_sigma': posterior_sigma,
            'posterior_log_sigma': posterior_log_sigma,
            'word_dist': word_dist,
            'estimated_labels': estimated_labels,
            'theta': theta
        }       
        
        return output
        
    def get_prior_weights(self):
        """Return the weights associated with the prior covariates.

        Returns a (n_components, n_prior_covars) tensor where entry [k, j]
        is the weight of covariate j on topic k's prior mean.
        Returns None if no prior covariates were configured.
        """
        if self.n_prior_covars == 0:
            return None
        return self.prior_covar_weights.weight.detach()

    @staticmethod
    def reparameterize(mu, logvar):
        """Reparameterize the theta distribution."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)
