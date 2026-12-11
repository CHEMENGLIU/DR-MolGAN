import numpy as np
import os
import csv
import time
import datetime
from collections import Counter, deque
from rdkit import Chem, RDLogger
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from utils import *
from models import Generator, Discriminator
from data_processing.sparse_molecular_dataset import SparseMolecularDataset



DEFAULT_REWARD_METRICS = [
    'synthetic_accessibility',
]
ALL_REWARD_METRICS = list(DEFAULT_REWARD_METRICS)


class Solver(object):
    """Solver for training and testing StarGAN."""

    def __init__(self, config):
        """Initialize configurations."""

        # Data loader.
        self.data = SparseMolecularDataset()
        self.data.load(config.mol_data_dir)


        self.z_dim = config.z_dim
        self.m_dim = self.data.atom_num_types    
        self.b_dim = self.data.bond_num_types
        self.g_conv_dim = config.g_conv_dim
        self.d_conv_dim = config.d_conv_dim
        self.lambda_gp = config.lambda_gp
        self.post_method = config.post_method

        self.metric = config.metric
        self.reward_metrics = self._parse_reward_metrics(config.metric)
        self.reward_loss_weight = getattr(config, 'reward_loss_weight', 1.0)
        self.reward_warmup_start = getattr(config, 'reward_warmup_start', 0)
        self.reward_warmup_end = getattr(config, 'reward_warmup_end', 0)
        self.diversity_loss_weight = getattr(config, 'diversity_loss_weight', 0.1)
        self.value_loss_weight = getattr(config, 'value_loss_weight', 1.0)
        self.connectivity_alpha = getattr(config, 'connectivity_alpha', 2.0)
        if self.connectivity_alpha <= 0:
            raise ValueError('connectivity_alpha must be greater than zero.')
        self.duplicate_cache_size = getattr(config, 'duplicate_cache_size', 5000)
        self.duplicate_penalty_power = getattr(config, 'duplicate_penalty_power', 0.5)
        self.duplicate_penalty_start = getattr(config, 'duplicate_penalty_start', 0)
        self.duplicate_penalty_warmup = getattr(config, 'duplicate_penalty_warmup', 0)
        if self.reward_loss_weight < 0:
            raise ValueError('reward_loss_weight must be non-negative.')
        if self.diversity_loss_weight < 0:
            raise ValueError('diversity_loss_weight must be non-negative.')
        if self.reward_warmup_start < 0:
            raise ValueError('reward_warmup_start must be non-negative.')
        if self.reward_warmup_end < self.reward_warmup_start:
            raise ValueError('reward_warmup_end must be greater than or equal to reward_warmup_start.')
        if self.duplicate_cache_size < 0:
            raise ValueError('duplicate_cache_size must be non-negative.')
        if self.duplicate_penalty_power < 0:
            raise ValueError('duplicate_penalty_power must be non-negative.')
        if self.duplicate_penalty_start < 0:
            raise ValueError('duplicate_penalty_start must be non-negative.')
        if self.duplicate_penalty_warmup < 0:
            raise ValueError('duplicate_penalty_warmup must be non-negative.')
        self._recent_generated_smiles = deque()
        self._recent_generated_counts = Counter()
        self.seed = getattr(config, 'seed', 42)
        checkpoint_steps = getattr(config, 'checkpoint_steps', None)
        self.checkpoint_steps = set(checkpoint_steps or [])
        """
        Reward metric allowed to affect generation: synthetic_accessibility.
        """

        # Training configurations.
        self.batch_size = config.batch_size
        self.num_iters = config.num_iters
        self.num_iters_decay = config.num_iters_decay
        self.g_lr = config.g_lr   
        self.d_lr = config.d_lr
        self.dropout = config.dropout
        self.n_critic = config.n_critic
        self.beta1 = config.beta1
        self.beta2 = config.beta2
        self.resume_iters = config.resume_iters

        # Test configurations.
        self.test_iters = config.test_iters
        self.num_samples = config.num_samples
        self.generate_batch_size = config.generate_batch_size
        self.target_unique_molecules = getattr(config, 'target_unique_molecules', 0)
        self.target_valid_molecules = getattr(config, 'target_valid_molecules', 0)
        self.max_generated_samples = getattr(config, 'max_generated_samples', 50000)
        self.progress_interval = getattr(config, 'progress_interval', 1000)
        # Miscellaneous.
        self.use_tensorboard = config.use_tensorboard
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('Using device: {}'.format(self.device))
        if self.device.type == 'cuda':
            print('CUDA device: {}'.format(torch.cuda.get_device_name(0)))

        # Directories.
        self.log_dir = config.log_dir
        self.model_save_dir = config.model_save_dir
        self.result_dir = config.result_dir

        # Step size.
        self.log_step = config.log_step
        self.model_save_step = config.model_save_step
        self.lr_update_step = config.lr_update_step

        # Build the model and tensorboard.
        self.build_model()
        if self.use_tensorboard:
            self.build_tensorboard()

    def build_model(self):
        """Create a generator and a discriminator."""
        self.G = Generator(self.g_conv_dim, self.z_dim,
                           self.data.vertexes,
                           self.data.bond_num_types,
                           self.data.atom_num_types,
                           self.dropout)
        self.D = Discriminator(self.d_conv_dim, self.m_dim, self.b_dim, self.dropout)
        self.V = Discriminator(self.d_conv_dim, self.m_dim, self.b_dim, self.dropout)

        self.g_optimizer = torch.optim.Adam(self.G.parameters(), self.g_lr, [self.beta1, self.beta2])
        self.d_optimizer = torch.optim.Adam(self.D.parameters(), self.d_lr, [self.beta1, self.beta2])
        self.v_optimizer = torch.optim.Adam(self.V.parameters(), self.g_lr, [self.beta1, self.beta2])
        self.print_network(self.G, 'G')
        self.print_network(self.D, 'D')
        self.print_network(self.V, 'V')

        self.G.to(self.device)
        self.D.to(self.device)
        self.V.to(self.device)

    def print_network(self, model, name):
        """Print out the network information."""
        num_params = 0
        for p in model.parameters():
            num_params += p.numel()
        print(model)
        print(name)
        print("The number of parameters: {}".format(num_params))

    def restore_model(self, resume_iters):
        """Restore the trained generator and discriminator."""
        G_path, D_path, V_path = self._checkpoint_paths(resume_iters)
        missing = [path for path in (G_path, D_path, V_path) if not os.path.exists(path)]
        if missing:
            available_steps = self._available_checkpoint_steps()
            message = [
                'Checkpoint step {} is incomplete or missing.'.format(resume_iters),
                'Missing files:',
                *['  {}'.format(path) for path in missing],
            ]
            if available_steps:
                message.append('Available complete checkpoint steps: {}'.format(
                    ', '.join(map(str, available_steps))
                ))
            else:
                message.append('No complete checkpoints found in {}.'.format(self.model_save_dir))
                message.append('Run training first or set --model_save_dir to a directory containing checkpoints.')
            raise FileNotFoundError('\n'.join(message))

        print('Loading the trained models from step {}...'.format(resume_iters))
        self.G.load_state_dict(torch.load(G_path, map_location=lambda storage, loc: storage))
        self.D.load_state_dict(torch.load(D_path, map_location=lambda storage, loc: storage))
        self.V.load_state_dict(torch.load(V_path, map_location=lambda storage, loc: storage))

    def _checkpoint_paths(self, step):
        return (
            os.path.join(self.model_save_dir, '{}-G.ckpt'.format(step)),
            os.path.join(self.model_save_dir, '{}-D.ckpt'.format(step)),
            os.path.join(self.model_save_dir, '{}-V.ckpt'.format(step)),
        )

    def _available_checkpoint_steps(self):
        if not os.path.isdir(self.model_save_dir):
            return []

        steps = []
        for filename in os.listdir(self.model_save_dir):
            if not filename.endswith('-G.ckpt'):
                continue
            step = filename[:-len('-G.ckpt')]
            if all(os.path.exists(path) for path in self._checkpoint_paths(step)):
                steps.append(step)
        return sorted(steps, key=lambda step: int(step) if str(step).isdigit() else str(step))

    def build_tensorboard(self):
        """Build a tensorboard logger."""
        from logger import Logger
        self.logger = Logger(self.log_dir)

    def update_lr(self, g_lr, d_lr):
        """Decay learning rates of the generator and discriminator."""
        for param_group in self.g_optimizer.param_groups:
            param_group['lr'] = g_lr
        for param_group in self.d_optimizer.param_groups:
            param_group['lr'] = d_lr
        for param_group in self.v_optimizer.param_groups:
            param_group['lr'] = g_lr
 
    def reset_grad(self):
        """Reset the gradient buffers."""
        self.g_optimizer.zero_grad()
        self.d_optimizer.zero_grad()
        self.v_optimizer.zero_grad()

    def denorm(self, x):
        """Convert the range from [-1, 1] to [0, 1]."""
        out = (x + 1) / 2
        return out.clamp_(0, 1)

    def gradient_penalty(self, y, x):


        """Compute gradient penalty: (L2_norm(dy/dx) - 1)**2."""
        weight = torch.ones(y.size()).to(self.device)

        dydx = torch.autograd.grad(outputs=y,
                                   inputs=x,
                                   grad_outputs=weight,
                                   retain_graph=True,
                                   create_graph=True,
                                   only_inputs=True)[0]     
        dydx = dydx.view(dydx.size(0), -1)

        dydx_l2norm = torch.sqrt(torch.sum(dydx**2, dim=1))

        return torch.mean((dydx_l2norm-1)**2)

    def joint_gradient_penalty(self, critic_output, edge_input, node_input, create_graph=True):
        """WGAN-GP penalty for the critic output with respect to both graph inputs."""
        grad_outputs = torch.ones_like(critic_output)
        edge_grad, node_grad = torch.autograd.grad(
            outputs=critic_output,
            inputs=[edge_input, node_input],
            grad_outputs=grad_outputs,
            retain_graph=True,
            create_graph=create_graph,
            only_inputs=True,
        )
        joint_grad = torch.cat(
            [edge_grad.reshape(edge_grad.size(0), -1),
             node_grad.reshape(node_grad.size(0), -1)],
            dim=1,
        )
        gradient_norm = torch.sqrt(torch.sum(joint_grad ** 2, dim=1) + 1e-12)
        penalty = torch.mean((gradient_norm - 1.0) ** 2)
        return penalty, gradient_norm

    def label2onehot(self, labels, dim):
        """Convert label indices to one-hot vectors."""
        out = torch.zeros(list(labels.size())+[dim]).to(self.device)
        out.scatter_(len(out.size())-1,labels.unsqueeze(-1),1.)
        return out


    def sample_z(self, batch_size):
        return np.random.normal(0, 1, size=(batch_size, self.z_dim))


    def _parse_reward_metrics(self, metric):
        if str(metric).strip().lower() == 'all':
            metrics = list(ALL_REWARD_METRICS)
        else:
            metrics = [m.strip().lower() for m in metric.split(',') if m.strip()]

        unknown = [m for m in metrics if m not in ALL_REWARD_METRICS]
        if unknown:
            raise ValueError('Unknown reward metrics: {}. Allowed metrics: {}'.format(
                ','.join(unknown),
                ','.join(ALL_REWARD_METRICS)
            ))

        return metrics or list(DEFAULT_REWARD_METRICS)

    def postprocess(self, inputs, method, temperature=1.):

        def listify(x):
            return x if type(x) == list or type(x) == tuple else [x]

        def delistify(x):
            return x if len(x) > 1 else x[0]

        if method == 'soft_gumbel':
            softmax = [F.gumbel_softmax(e_logits.contiguous().view(-1,e_logits.size(-1))
                       / temperature, hard=False).view(e_logits.size())
                       for e_logits in listify(inputs)]
        elif method == 'hard_gumbel':


            softmax = [F.gumbel_softmax(e_logits.contiguous().view(-1,e_logits.size(-1))
                       / temperature, hard=True).view(e_logits.size())
                       for e_logits in listify(inputs)]
        else:
            softmax = [F.softmax(e_logits / temperature, -1)
                       for e_logits in listify(inputs)]

        return [delistify(e) for e in (softmax)]

    def reward(self, mols):
        return MolecularMetrics.reward_scores(mols, metrics=self.reward_metrics)

    @staticmethod
    def linear_warmup(step, start, end):
        """Return a linear 0-to-1 multiplier for one-based training ``step``."""
        if step < start:
            return 0.0
        if end <= start:
            return 1.0
        return float(np.clip((step - start) / float(end - start), 0.0, 1.0))

    def reward_guidance_weight(self, step):
        strength = self.linear_warmup(
            step, self.reward_warmup_start, self.reward_warmup_end
        )
        return self.reward_loss_weight * strength

    def duplicate_penalty_strength(self, step):
        return self.linear_warmup(
            step,
            self.duplicate_penalty_start,
            self.duplicate_penalty_start + self.duplicate_penalty_warmup,
        )

    @staticmethod
    def batch_diversity_loss(edges, nodes):
        """Return mean off-diagonal cosine similarity of soft graph tensors."""
        batch_size = edges.size(0)
        if batch_size < 2:
            return edges.sum() * 0.0

        def off_diagonal_cosine_mean(tensor):
            flattened = tensor.reshape(batch_size, -1)
            normalized = F.normalize(flattened, p=2, dim=1, eps=1e-12)
            similarity = torch.mm(normalized, normalized.t())
            diagonal = torch.diagonal(similarity).sum()
            return (similarity.sum() - diagonal) / (batch_size * (batch_size - 1))

        node_similarity = off_diagonal_cosine_mean(nodes)
        edge_similarity = off_diagonal_cosine_mean(edges)
        return 0.5 * (node_similarity + edge_similarity)

    def duplicate_frequency_weights(self, mols, update_cache=True, strength=1.0):
        """Return sliding-window duplicate weights for generated molecules.

        A valid canonical SMILES seen ``n`` times in the recent cache receives
        ``(1 + n) ** (-duplicate_penalty_power * strength)``. Invalid molecules
        retain a neutral weight because their chemical reward is already zero.
        The cache is updated even when ``strength`` is zero, so the recent
        generation history is available when the scheduled penalty begins.
        """
        weights = np.ones(len(mols), dtype=np.float32)
        if self.duplicate_cache_size == 0:
            return weights

        effective_power = self.duplicate_penalty_power * float(np.clip(strength, 0.0, 1.0))

        for index, mol in enumerate(mols):
            smiles = canonical_smiles_from_mol(mol)
            if smiles is None:
                continue

            previous_count = self._recent_generated_counts[smiles]
            if effective_power > 0:
                weights[index] = (1.0 + previous_count) ** (-effective_power)

            if update_cache:
                self._recent_generated_smiles.append(smiles)
                self._recent_generated_counts[smiles] += 1
                if len(self._recent_generated_smiles) > self.duplicate_cache_size:
                    expired = self._recent_generated_smiles.popleft()
                    self._recent_generated_counts[expired] -= 1
                    if self._recent_generated_counts[expired] <= 0:
                        del self._recent_generated_counts[expired]

        return weights

    def _tensorboard_step(self):
        try:
            return int(self.test_iters)
        except (TypeError, ValueError):
            return 0

    def _log_generation_metrics_to_tensorboard(self, metrics):
        if not self.use_tensorboard:
            return

        step = self._tensorboard_step()
        for tag in ('strict_connected_validity', 'uniqueness', 'novelty', 'diversity'):
            self.logger.scalar_summary('test/generation/{}'.format(tag), metrics[tag], step)

    def sample_fake_mols(self, batch_size):
        z = torch.from_numpy(self.sample_z(batch_size)).to(self.device).float()
        edges_logits, nodes_logits = self.G(z)
        edges_hard, nodes_hard = self.postprocess((edges_logits, nodes_logits), 'hard_gumbel')
        edges_hard = torch.max(edges_hard, -1)[1]
        nodes_hard = torch.max(nodes_hard, -1)[1]

        return [
            self.data.matrices2mol(
                n_.data.cpu().numpy(), e_.data.cpu().numpy(),
                strict=True, require_connected=True
            )
            for e_, n_ in zip(edges_hard, nodes_hard)]

    def train(self):
        RDLogger.DisableLog('rdApp.*')

        # Learning rate cache for decaying.
        g_lr = self.g_lr
        d_lr = self.d_lr

        # Start training from scratch or resume training.
        start_iters = 0
        if self.resume_iters:
            start_iters = self.resume_iters
            self.restore_model(self.resume_iters)

        # Start training.
        print('Start training...')
        start_time = time.time()
        for i in range(start_iters, self.num_iters):
            mols, _, _, a, x, _, _, _, _ = self.data.next_train_batch(self.batch_size)
            z = self.sample_z(a.shape[0])

            # =================================================================================== #
            #                             1. Preprocess input data                                #
            # =================================================================================== #

            a = torch.from_numpy(a).to(self.device).long()
            x = torch.from_numpy(x).to(self.device).long()
            a_tensor = self.label2onehot(a, self.b_dim)
            x_tensor = self.label2onehot(x, self.m_dim)
            z = torch.from_numpy(z).to(self.device).float()

            # =================================================================================== #
            #                             2. Train the discriminator                              #
            # =================================================================================== #

            # Compute loss with real images.
            logits_real, features_real = self.D(a_tensor, None, x_tensor)
            d_loss_real = - torch.mean(logits_real)

            # Compute loss with fake images.
            edges_logits, nodes_logits = self.G(z)
            # Postprocess with Gumbel softmax
            (edges_hat, nodes_hat) = self.postprocess((edges_logits, nodes_logits), self.post_method)
            logits_fake, features_fake = self.D(edges_hat, None, nodes_hat)
            d_loss_fake = torch.mean(logits_fake)


            eps = torch.rand(logits_real.size(0),1,1,1).to(self.device)
            x_int0 = (eps * a_tensor + (1. - eps) * edges_hat).requires_grad_(True)
            x_int1 = (eps.squeeze(-1) * x_tensor + (1. - eps.squeeze(-1)) * nodes_hat).requires_grad_(True)
            critic_interp, hidden_interp = self.D(x_int0, None, x_int1)
            joint_gp, joint_gradient_norm = self.joint_gradient_penalty(
                critic_interp,
                x_int0,
                x_int1,
                create_graph=True,
            )
            d_loss_gp = joint_gp


            # Backward and optimize.
            d_loss = d_loss_fake + d_loss_real + self.lambda_gp * d_loss_gp
            self.reset_grad()
            d_loss.backward()
            self.d_optimizer.step()

            # Logging.
            loss = {}
            loss['D/loss_real'] = d_loss_real.item()
            loss['D/loss_fake'] = d_loss_fake.item()
            loss['D/loss_gp'] = d_loss_gp.item()
            loss['D/loss_gp_weighted'] = (self.lambda_gp * d_loss_gp).item()
            loss['D/joint_gp_diagnostic'] = joint_gp.item()
            loss['D/joint_gradient_norm_mean'] = joint_gradient_norm.mean().item()
            loss['D/joint_gradient_norm_std'] = joint_gradient_norm.std(unbiased=False).item()
            
            # =================================================================================== #
            #                               3. Train the generator and value network              #
            # =================================================================================== #

            if (i+1) % self.n_critic == 0:
                training_step = i + 1
                reward_guidance_weight = self.reward_guidance_weight(training_step)
                duplicate_penalty_strength = self.duplicate_penalty_strength(training_step)
                # Z-to-target
                edges_logits, nodes_logits = self.G(z)
                # Postprocess with Gumbel softmax
                (edges_hat, nodes_hat) = self.postprocess((edges_logits, nodes_logits), self.post_method)
                logits_fake, features_fake = self.D(edges_hat, None, nodes_hat)
                g_loss_fake = - torch.mean(logits_fake)

                # Real and fake rewards from non-differentiable molecular metrics.
                rewardR = torch.from_numpy(self.reward(mols)).to(self.device)
                # Use the same Gumbel sample seen by V for its reward target.
                edges_hard = torch.max(edges_hat.detach(), -1)[1]
                nodes_hard = torch.max(nodes_hat.detach(), -1)[1]
                converted = [
                    self.data.matrices2mol_with_connectivity(
                        n_.cpu().numpy(), e_.cpu().numpy()
                    )
                    for e_, n_ in zip(edges_hard, nodes_hard)
                ]
                mols_fake = [item[0] for item in converted]
                connectivity = np.asarray([item[1] for item in converted], dtype=np.float32)
                property_reward = self.reward(mols_fake)
                connectivity_weight = connectivity ** self.connectivity_alpha
                reward_before_duplicate = property_reward * connectivity_weight.reshape(-1, 1)
                duplicate_weight = self.duplicate_frequency_weights(
                    mols_fake,
                    update_cache=True,
                    strength=duplicate_penalty_strength,
                )
                # V learns only the stationary, structure-dependent base reward.
                # Duplicate frequency is history-dependent and remains diagnostic only.
                rewardF_np = reward_before_duplicate
                duplicate_adjusted_reward = (
                    reward_before_duplicate * duplicate_weight.reshape(-1, 1)
                )
                rewardF = torch.from_numpy(rewardF_np).to(self.device)

                # Train V to predict rewards. Detach fake graphs so this loss updates V, not G.
                value_logit_real, _ = self.V(a_tensor, None, x_tensor, torch.sigmoid)
                value_logit_fake_for_v, _ = self.V(
                    edges_hat.detach(),
                    None,
                    nodes_hat.detach(),
                    torch.sigmoid,
                )
                v_loss = torch.mean(
                    (value_logit_real - rewardR) ** 2
                    + (value_logit_fake_for_v - rewardF) ** 2
                )
                self.reset_grad()
                (self.value_loss_weight * v_loss).backward()
                self.v_optimizer.step()

                # Train G to maximize the predicted reward of generated molecules.
                value_logit_fake_for_g, _ = self.V(edges_hat, None, nodes_hat, torch.sigmoid)
                reward_loss = -torch.mean(value_logit_fake_for_g)
                diversity_loss = self.batch_diversity_loss(edges_hat, nodes_hat)
                #f_loss = (torch.mean(features_real, 0) - torch.mean(features_fake, 0)) ** 2

                # Backward and optimize.
                g_loss = (
                    g_loss_fake
                    + reward_guidance_weight * reward_loss
                    + self.diversity_loss_weight * diversity_loss
                )
                self.reset_grad()
                g_loss.backward()
                self.g_optimizer.step()

                # Logging.
                loss['G/loss_fake'] = g_loss_fake.item()
                loss['G/loss_reward'] = reward_loss.item()
                loss['G/reward_guidance_weight'] = reward_guidance_weight
                loss['G/loss_diversity'] = diversity_loss.item()
                loss['G/loss_diversity_weighted'] = (
                    self.diversity_loss_weight * diversity_loss
                ).item()
                loss['G/diversity_loss_weight'] = self.diversity_loss_weight
                loss['V/loss_value'] = v_loss.item()
                loss['V/fake_reward_pred'] = value_logit_fake_for_g.mean().item()
                loss['reward/fake_actual'] = rewardF.mean().item()
                loss['reward/fake_value_target'] = rewardF.mean().item()
                loss['reward/fake_duplicate_adjusted_monitor'] = float(
                    duplicate_adjusted_reward.mean()
                )
                loss['reward/fake_property'] = property_reward.mean().item()
                loss['reward/fake_connectivity'] = connectivity.mean().item()
                loss['reward/fake_connectivity_weight'] = connectivity_weight.mean().item()
                loss['reward/fake_pre_duplicate'] = reward_before_duplicate.mean().item()
                loss['reward/fake_duplicate_weight'] = duplicate_weight.mean().item()
                loss['reward/fake_duplicate_fraction'] = (duplicate_weight < 1.0).mean().item()
                loss['reward/duplicate_penalty_strength'] = duplicate_penalty_strength

            # =================================================================================== #
            #                                 4. Miscellaneous                                    #
            # =================================================================================== #

            # Print out training information.
            if (i+1) % self.log_step == 0:
                et = time.time() - start_time
                et = str(datetime.timedelta(seconds=et))[:-7]
                log = "Elapsed [{}], Iteration [{}/{}]".format(et, i+1, self.num_iters)

                # Log update
                with torch.no_grad():
                    # Logging validity is strict: sanitized and fully connected.
                    log_mols_fake = self.sample_fake_mols(a.shape[0])

                _, real_scores = all_scores(mols, self.data, norm=True)
                _, fake_scores = all_scores(log_mols_fake, self.data, norm=True)
                m0 = {'real/{}'.format(k): v for k, v in real_scores.items()}
                m0.update({'fake/{}'.format(k): v for k, v in fake_scores.items()})
                loss.update(m0)
                for tag, value in loss.items():
                    log += ", {}: {:.4f}".format(tag, value)
                print(log)

                if self.use_tensorboard:
                    for tag, value in loss.items():
                        self.logger.scalar_summary(tag, value, i+1)
                    self.logger.flush()

            # Save model checkpoints.
            should_save = (
                (self.checkpoint_steps and (i + 1) in self.checkpoint_steps)
                or (not self.checkpoint_steps and (i + 1) % self.model_save_step == 0)
            )
            if should_save:
                G_path = os.path.join(self.model_save_dir, '{}-G.ckpt'.format(i+1))
                D_path = os.path.join(self.model_save_dir, '{}-D.ckpt'.format(i+1))
                V_path = os.path.join(self.model_save_dir, '{}-V.ckpt'.format(i+1))
                torch.save(self.G.state_dict(), G_path)
                torch.save(self.D.state_dict(), D_path)
                torch.save(self.V.state_dict(), V_path)
                print('Saved model checkpoints into {}...'.format(self.model_save_dir))

            # Decay learning rates.
            if (i+1) % self.lr_update_step == 0 and (i+1) > (self.num_iters - self.num_iters_decay):
                g_lr -= (self.g_lr / float(self.num_iters_decay))
                d_lr -= (self.d_lr / float(self.num_iters_decay))
                self.update_lr(g_lr, d_lr)
                print ('Decayed learning rates, g_lr: {}, d_lr: {}.'.format(g_lr, d_lr))

        if self.use_tensorboard:
            self.logger.close()

    def test(self):
        RDLogger.DisableLog('rdApp.*')

        # Load the trained generator.
        if any(not os.path.exists(path) for path in self._checkpoint_paths(self.test_iters)):
            available_steps = self._available_checkpoint_steps()
            if available_steps:
                fallback_step = available_steps[-1]
                print(
                    'Checkpoint step {} was not found. Using latest available step {} instead.'.format(
                        self.test_iters, fallback_step
                    )
                )
                self.test_iters = fallback_step

        self.restore_model(self.test_iters)
        self.G.eval()
        self.D.eval()
        self.V.eval()

        with torch.no_grad():
            mols = []
            generated = 0
            valid_smiles = []
            unique_smiles = []
            unique_seen = set()
            target_unique = max(0, int(self.target_unique_molecules or 0))
            target_valid = max(0, int(self.target_valid_molecules or 0))
            has_target = target_unique > 0 or target_valid > 0
            sample_limit = self.num_samples if not has_target else max(self.num_samples, self.max_generated_samples)
            next_progress = self.progress_interval if self.progress_interval > 0 else None

            while generated < sample_limit:
                remaining = sample_limit - generated
                current_batch = min(self.generate_batch_size, remaining)
                z = self.sample_z(current_batch)
                z = torch.from_numpy(z).to(self.device).float()

                edges_logits, nodes_logits = self.G(z)
                edges_hard, nodes_hard = self.postprocess((edges_logits, nodes_logits), 'hard_gumbel')
                edges_hard, nodes_hard = torch.max(edges_hard, -1)[1], torch.max(nodes_hard, -1)[1]
                batch_mols = [self.data.matrices2mol(
                                  n_.data.cpu().numpy(), e_.data.cpu().numpy(),
                                  strict=True, require_connected=True)
                              for e_, n_ in zip(edges_hard, nodes_hard)]
                mols.extend(batch_mols)
                generated += current_batch

                if has_target:
                    for mol in batch_mols:
                        smiles = canonical_smiles_from_mol(mol)
                        if smiles is None:
                            continue

                        valid_smiles.append(smiles)
                        if smiles not in unique_seen:
                            unique_seen.add(smiles)
                            unique_smiles.append(smiles)

                    if next_progress is not None and generated >= next_progress:
                        print(
                            'Generated {}, strict valid molecules {}/{}, unique strict valid molecules {}/{}'.format(
                                generated,
                                len(valid_smiles),
                                target_valid if target_valid > 0 else '-',
                                len(unique_smiles),
                                target_unique if target_unique > 0 else '-'
                            )
                        )
                        while next_progress is not None and generated >= next_progress:
                            next_progress += self.progress_interval

                    valid_target_met = target_valid <= 0 or len(valid_smiles) >= target_valid
                    unique_target_met = target_unique <= 0 or len(unique_smiles) >= target_unique
                    if valid_target_met and unique_target_met:
                        break

            # Log update
            m0, m1 = all_scores(mols, self.data, norm=True)     # 'mols' is output of Fake Reward
            m0 = {k: float(np.array(v).mean()) if len(v) > 0 else 0.0 for k, v in m0.items()}
            m0.update(m1)
            log = "Test Results"
            for tag, value in m0.items():
                log += ", {}: {:.4f}".format(tag, value)
            print(log)

            train_smiles = training_canonical_smiles(self.data)
            gen_metrics = generation_metrics(mols, train_smiles)
            metrics_log = (
                'Generation Metrics, strict connected validity: {strict_connected_validity:.4f}, '
                'uniqueness: {uniqueness:.4f}, '
                'novelty: {novelty:.4f}, diversity: {diversity:.4f}, '
                'average SA score: {average_sa_score:.4f}, '
                'valid: {valid_count}/{sampled_count}, unique: {unique_count}, '
                'novel: {novel_count}, training molecules: {train_count}'
            ).format(**gen_metrics)
            print(metrics_log)
            self._log_generation_metrics_to_tensorboard(gen_metrics)

        os.makedirs(self.result_dir, exist_ok=True)
        result_tag = (
            f'{self.test_iters}' if not has_target else
            f'{self.test_iters}_valid{target_valid}_unique{target_unique}'
        )
        report_path = os.path.join(self.result_dir, f'scores_step_{result_tag}.txt')
        metrics_path = os.path.join(self.result_dir, f'generation_metrics_{result_tag}.csv')
        with open(report_path, 'w') as f:
            f.write(log + '\n')
            f.write(metrics_log + '\n')

        if not has_target:
            valid_smiles = []
            for mol in mols:
                smiles = canonical_smiles_from_mol(mol)
                if smiles is not None:
                    valid_smiles.append(smiles)

            unique_smiles = list(dict.fromkeys(valid_smiles))
        elif len(unique_smiles) > target_unique:
            unique_smiles = unique_smiles[:target_unique]

        ranked_smiles = MolecularMetrics.rank_smiles_by_quality(unique_smiles)
        unique_smiles = [item[0] for item in ranked_smiles]
        smiles_path = os.path.join(self.result_dir, f'generated_smiles_{result_tag}.txt')
        all_smiles_path = os.path.join(self.result_dir, f'generated_smiles_all_{result_tag}.txt')
        scored_smiles_path = os.path.join(self.result_dir, f'generated_smiles_scores_{result_tag}.csv')
        all_molecule_scores_path = os.path.join(self.result_dir, f'generated_molecule_scores_all_{result_tag}.csv')

        with open(smiles_path, 'w') as f:
            for smiles in unique_smiles:
                f.write(smiles + '\n')

        with open(all_smiles_path, 'w') as f:
            for smiles in valid_smiles:
                f.write(smiles + '\n')

        with open(scored_smiles_path, 'w') as f:
            f.write('smiles,synthetic_accessibility_sa_score\n')
            for smiles, _, _, sa_score, _ in ranked_smiles:
                f.write('{},{}\n'.format(smiles, '{:.4f}'.format(sa_score)))

        with open(all_molecule_scores_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'sample_index',
                'valid',
                'canonical_smiles',
                'synthetic_accessibility_sa_score',
            ])
            for sample_index, mol in enumerate(mols, start=1):
                canonical = canonical_smiles_from_mol(mol)
                writer.writerow([
                    sample_index,
                    1 if canonical is not None else 0,
                    canonical or '',
                    '{:.4f}'.format(MolecularMetrics.synthetic_accessibility_score(mol)),
                ])

        with open(metrics_path, 'w') as f:
            f.write('metric,value\n')
            for key in (
                'sampled_count',
                'valid_count',
                'unique_count',
                'novel_count',
                'train_count',
                'strict_connected_validity',
                'uniqueness',
                'novelty',
                'diversity',
                'average_pairwise_similarity',
                'average_sa_score',
                'min_sa_score',
                'max_sa_score',
            ):
                f.write('{},{}\n'.format(key, gen_metrics[key]))

        with open(report_path, 'a') as f:
            f.write('Sampled molecule count: {}\n'.format(len(mols)))
            f.write('Valid SMILES count: {}\n'.format(len(valid_smiles)))
            f.write('Unique valid SMILES count: {}\n'.format(len(unique_smiles)))
            f.write('Average SA score: {:.4f}\n'.format(gen_metrics['average_sa_score']))
            f.write('Generation metrics file: {}\n'.format(metrics_path))
            f.write('Per-molecule scores file: {}\n'.format(all_molecule_scores_path))
            if target_unique > 0:
                f.write('Target unique SMILES count: {}\n'.format(target_unique))
            if target_valid > 0:
                f.write('Target strict valid molecule count: {}\n'.format(target_valid))
            if has_target:
                f.write('Max generated sample limit: {}\n'.format(sample_limit))

        print('Saved test results into {}...'.format(self.result_dir))
        print('Saved generation metrics into {}...'.format(metrics_path))
        print('Saved per-molecule scores into {}...'.format(all_molecule_scores_path))
        print('Sampled molecule count: {}'.format(len(mols)))
        print('Valid SMILES count: {}'.format(len(valid_smiles)))
        print('Unique valid SMILES count: {}'.format(len(unique_smiles)))
        print('Average SA score: {:.4f}'.format(gen_metrics['average_sa_score']))
