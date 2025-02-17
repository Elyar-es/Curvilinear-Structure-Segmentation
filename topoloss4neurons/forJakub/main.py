import os
import sys
import logging
import argparse
import itertools
import numpy as np
from copy import deepcopy
from shutil import copyfile
from collections import namedtuple
from skimage.external import tifffile
from scipy.ndimage.morphology import binary_dilation
import torch

import networktraining as nt

import topoloss4neurons
from topoloss4neurons.networks import UNet
from topoloss4neurons.dru import druv2
from topoloss4neurons import load_dataset

logger = logging.getLogger(__name__)

ExtDataPoint = namedtuple("ExtDataPoint", ['image', 'label', 'weights'])


class TrainingStep(object):

    def __init__(self, batch_size, crop_size, dataset, probas, malis_lr, malis_lr_pos):
        self.batch_size = batch_size
        self.crop_size = crop_size
        self.dataset = dataset
        self.probas = probas
        self.malis_lr = malis_lr
        self.malis_lr_pos = malis_lr_pos

    def __call__(self, iterations, network, optimizer, lr_scheduler, loss_function1, loss_function2):

        minibatch = [self.dataset[i] for i in np.random.choice(np.arange(len(self.dataset)),
                                                               self.batch_size,
                                                               replace=False,
                                                               p=self.probas)]

        images = [dp.image for dp in minibatch]
        labels = [dp.label for dp in minibatch]
        # weights = [dp.weights for dp in minibatch]

        # --- augmentations ---
        # since we perform rotation, we first crop a bigger patch
        f = []
        s = np.sqrt(self.crop_size[0]**2+self.crop_size[1]**2)
        f.append( lambda sample: nt.crop(sample, (int(s),int(s)), "random") )
        f.append( lambda sample: nt.random_rotation_2d(sample, range=(-180,180)) )
        f.append( lambda sample: nt.crop(sample, self.crop_size, "center") )
        f.append( lambda sample: nt.random_flip(sample, axis=(0,1), p=(0.5,0.5)) )
        images, labels = nt.process_in_batch(f, images, labels)

        # f = lambda image: nt.random_intensity_remap(image, 0.1)
        # images = nt.process_in_batch(f, images)
        # --- augmentations ---

        images  = np.transpose(np.float32(images), (0, 3, 1, 2))
        labels  = np.transpose(np.float32(labels)[:,:,:,None], (0, 3, 1, 2))
        # weights  = np.transpose(np.float32(weights), (0, 3, 1, 2))

        images  = nt.to_torch(images).cuda()
        labels  = nt.to_torch(labels).cuda()
        # weights = nt.to_torch(weights).cuda()

        h0, s0 = generate_sh_inits_wei(images, hidden_size = 1024)

        pred = network(images, h0, s0)

        loss1 = loss_function1(pred[0], labels)
        loss12 = loss_function1(pred[1], labels)
        loss13 = loss_function1(pred[2], labels)

        if iterations > 30000:
            loss2 = loss_function2(pred[2], labels, self.malis_lr, self.malis_lr_pos)

            loss = loss1 + loss12 + loss2 + loss13
            loss_v1 = float(nt.from_torch(loss1))
            loss_v12 = float(nt.from_torch(loss12))
            loss_v2 = float(nt.from_torch(loss2))
            loss_v13 = float(nt.from_torch(loss13))

            if np.isnan(loss_v1) or np.isinf(loss_v1):
                return {"loss_mse": loss_v13,
                        "loss_mse1": loss_v1,
                        "loss_mse2": loss_v12,
                        "loss_malis": loss_v2,
                        "loss_total": loss_v13+loss_v2,
                        "pred": nt.from_torch(pred),
                        "labels": nt.from_torch(labels)}
        else:
            loss = loss1 + loss12 + loss13
            loss_v1 = float(nt.from_torch(loss1))
            loss_v12 = float(nt.from_torch(loss12))
            loss_v13 = float(nt.from_torch(loss13))
            loss_v2 = 0
            if np.isnan(loss_v1) or np.isinf(loss_v1):
                return {"loss_mse": loss_v13,
                        "loss_mse1": loss_v1,
                        "loss_mse2": loss_v12,
                        "loss_malis": 0,
                        "loss_total": loss_v13,
                        "pred": nt.from_torch(pred),
                        "labels": nt.from_torch(labels)}

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()

        return {"loss_mse": float(loss_v13),
                "loss_mse1": float(loss_v1),
                "loss_mse2": float(loss_v12),
                "loss_malis": float(loss_v2),
                "loss_total": float(loss_v13+loss_v2)}

class Validation(object):

    def __init__(self, crop_size, margin_size, dataset, out_channels, output_path):
        self.crop_size = crop_size
        self.margin_size = margin_size
        self.dataset = dataset
        self.out_channels = out_channels
        self.output_path = output_path
        self.bestqual = 0
        self.bestqual_iter = 0

    def __call__(self, iteration, network, loss_function1):

        losses = [0]
        scores = {"dice":[], "f1":[], "precision":[], "recall":[]}

        def process_chunk(chunk):
            h0, s0 = generate_sh_inits_wei_val(hidden_size = 1024)
            pred = network(chunk, h0, s0)[2]
            return pred
        if (iteration > 20000):
            losses = []
            network.train(False)
            with nt.torch_no_grad:
                for i,dp in enumerate(self.dataset):

                    image_i = np.transpose(np.float32(dp.image[None]), (0, 3, 1, 2))
                    label_i = np.transpose(np.float32(dp.label[None]), (0, 3, 1, 2))

                    image_i  = nt.to_torch(image_i, volatile=True).cuda()
                    label_i  = nt.to_torch(label_i, volatile=True).cuda()


                    out_shape = (image_i.shape[0],self.out_channels,*image_i.shape[2:])
                    pred_i = nt.to_torch(np.empty(out_shape, np.float32), volatile=True).cuda()
                    pred_i = nt.process_in_chuncks(image_i, pred_i, process_chunk,
                                                   self.crop_size, self.margin_size)

                    loss_mse = loss_function1(pred_i, label_i)
                    # loss_malis = loss_function2(pred_i, label_i)
                    loss_v1 = float(nt.from_torch(loss_mse))
                    # loss_v2 = float(nt.from_torch(loss_malis))
                    losses.append(loss_v1)

                    pred_np = nt.from_torch(pred_i)
                    label_np = nt.from_torch(label_i)[0]

                    label_mask = (label_np==0)

                    pred_mask = np.argmax(pred_np, axis=0)

                    corr, comp, qual = topoloss4neurons.correctness_completeness_quality(pred_mask, label_mask, slack=3)

    #                 dice  = nt.dice_score(pred_mask, label_np)
    #                 pr,re = nt.precision_recall(pred_mask, label_np)
    #                 f1    = nt.f1(pred_mask, label_np)

    #                 scores["dice"].append(dice)
                    scores["precision"].append(corr)
                    scores["recall"].append(comp)
                    scores["f1"].append(qual)

                    # save the prediction here
                    if True:
                        output_valid = os.path.join(self.output_path, "output_valid")
                        nt.mkdir(output_valid)
#                         np.save(os.path.join(output_valid, "pred_{:06d}_final.npy".format(i,iteration)), pred_np)
                        np.save(os.path.join(output_valid, "pred_{:06d}_iter{:06d}.npy".format(i,iteration)), pred_np)

            scores["f1"] = np.nan_to_num(scores["f1"])
            pre_total = np.mean(scores["precision"])
            rec_total = np.mean(scores["recall"])
            qual_total = np.mean(scores["f1"])

            if self.bestqual < qual_total:
                self.bestqual = qual_total
                for i in range(len(self.dataset_val)):
                    np.save(os.path.join(output_valid, "pred_{:06d}_bestqual.npy".format(i,iteration)), preds[i])
                self.bestqual_iter = iteration
                utils.torch_save(os.path.join(self.output_path, "network_bestqual.pickle"),
                                 network.state_dict())

            network.train(True)

            logger.info("\tMean loss: {}".format(np.mean(losses)))
    #         logger.info("\tMean dice-score: {:0.3f}".format(np.mean(scores["dice"])))
            logger.info("\tMean prec/rec: {:0.3f}/{:0.3f}".format(np.mean(scores["precision"]), np.mean(scores["recall"])))
            logger.info("\tMean f1: {:0.3f}".format(np.mean(scores["f1"])))
            logger.info("\tPercentile losses: {}".format(np.percentile(losses, [0, 25, 50, 75, 100])))

            logger.info("Best qual is {} in iter {}".format(self.bestqual, self.bestqual_iter))
    #         logger.info("\tPercentile f1: {}".format(np.percentile(scores["f1"], [0, 25, 50, 75, 100])))

        return {"loss": np.mean(losses),
                "mean_precision": np.mean(scores["precision"]),
                "mean_recall": np.mean(scores["recall"]),
                "mean_f1": np.mean(scores["f1"]),
                "losses": np.float_(losses),
                "scores": scores}

def process_dataset(dp, in_channels):
    if in_channels<=1:
        image = dp.image[:,:,None] # adding one dimension
        label = dp.distlbl[:,:,None]
        # weight = dp.weights[:,:,None]
    else:
        image = dp.image
        label = dp.distlbl[:,:,None]
        # weight = dp.weights[:,:,None]

    return ExtDataPoint(image, label, None)

def generate_sh_inits_wei(images, hidden_size = 256):
    n_classes=1
    W, H = images.shape[2], images.shape[3]
    w = int(np.floor(np.floor(np.floor(W/2)/2)/2)/2) ##ss assuming 4 x /2 resolution reduction at the point of recursion
    h = int(np.floor(np.floor(np.floor(H/2)/2)/2)/2)

    h0 = torch.ones([images.shape[0], hidden_size, w, h],
                                dtype=torch.float32)

    s0 = torch.ones([images.shape[0], n_classes, W, H],
                                dtype=torch.float32) ##ss changed from ones to zeros

    return h0.cuda(), s0.cuda()

def generate_sh_inits_wei_val(hidden_size = 256):
    n_classes=1
    W, H = 512, 512
    w = int(np.floor(np.floor(np.floor(W/2)/2)/2)/2) ##ss assuming 4 x /2 resolution reduction at the point of recursion
    h = int(np.floor(np.floor(np.floor(H/2)/2)/2)/2)

    h0 = torch.ones([1, hidden_size, w, h],
                                dtype=torch.float32)

    s0 = torch.ones([1, n_classes, W, H],
                                dtype=torch.float32) ##ss changed from ones to zeros

    return h0.cuda(), s0.cuda()

def main(config_file="main.config"):

    torch.set_num_threads(1)
    #cv2.setNumThreads(8)

    __c__ = nt.yaml_read(config_file)
    output_path = __c__["output_path"]
    dataset = __c__["dataset"]
    batch_size = __c__["batch_size"]
    threshold = __c__["threshold"]
    malis_lr = __c__["malis_lr"]
    malis_lr_pos = __c__["malis_lr_pos"]

    nt.mkdir(output_path)
    nt.config_logger(os.path.join(output_path, "main.log"))

    copyfile(config_file, os.path.join(output_path, "main.config"))
    copyfile(__file__, os.path.join(output_path, "main.py"))

    logger.info("Command line: {}".format(' '.join(sys.argv)))

    logger.info("Loading training dataset '{}'...".format(dataset))
    dataset_training = load_dataset(dataset, "training", size="train", labels="all", each=1, threshold=threshold)
    logger.info("Done. {} datapoints loaded.".format(len(dataset_training)))

    logger.info("Loading validation dataset '{}'...".format(dataset))
    dataset_validation = load_dataset(dataset, "testing", size="test", labels="all", each=1, threshold=threshold)
    logger.info("Done. {} datapoints loaded.".format(len(dataset_validation)))

    if batch_size>len(dataset_training):
        new_batch_size = len(dataset_training)
        logger.info("Batch-size is larger than the dataset! We set batch_size from {} to {}".format(batch_size, new_batch_size))
        batch_size = new_batch_size

    logger.info("Generating labels...")
    f = lambda dp: process_dataset(dp, __c__["in_channels"])
    dataset_training = [f(dp) for dp in dataset_training]
    dataset_validation = [f(dp) for dp in dataset_validation]

    training_step = TrainingStep(batch_size,
                                 tuple(__c__["crop_size"]),
                                 dataset_training,
                                 None, malis_lr, malis_lr_pos)
    validation = Validation(tuple(__c__["crop_size_test"]),
                            tuple(__c__["margin_size"]),
                            dataset_validation,
                            __c__["num_classes"],
                            output_path)

    logger.info("Creating model...")
    network = druv2( args=None,
                     n_classes=1,
                     initial=1,
                     steps=3,
                     gate=3,
                     hidden_size=32,
                     feature_scale=0.5,
                     is_deconv=True,
                     in_channels=3,
                     is_batchnorm=True).cuda()

    # network.load_state_dict(torch.load("./network_100000.pickle"))
    # network.train(True)
    optimizer = torch.optim.Adam(network.parameters(), lr=__c__["lr"],
                                 weight_decay=__c__["weight_decay"])

    if __c__["lr_decay"]:
        lr_lambda = lambda it: 1/(1+it*__c__["lr_decay_factor"])
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        lr_scheduler = None

    # weights =
    if malis_lr_pos == 0:
        loss_function_malis = nt.losses.MALISLoss_window().cuda()
    else:
        loss_function_malis = nt.losses.MALISLoss_window_pos().cuda()

    loss_function_mse = nt.losses.MSELoss().cuda()

    logger.info("Running...")
    trainer = nt.Trainer(training_step=lambda iter: training_step(iter, network, optimizer,
                                                                lr_scheduler, loss_function_mse, loss_function_malis),
                         validation   =lambda iter: validation(iter, network, loss_function_mse),
                         valid_every=__c__["valid_every"],
                         print_every=__c__["print_every"],
                         save_every=__c__["save_every"],
                         save_path=output_path,
                         save_objects={"network":network},
                         save_callback=None)

    trainer.run_for(__c__["num_iters"])

if __name__ == "__main__":

    def str2bool(v):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", "-c", type=str, default="config.config")

    args = parser.parse_args()

    main(**vars(args))

# CUDA_VISIBLE_DEVICES=3 python main_baseline_2d.py -c config.config


